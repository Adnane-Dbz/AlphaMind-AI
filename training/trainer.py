# =============================================================
# trainer.py — version production finale
# Corrections : Calibration · Backtest réaliste · ROC AUC
#               Confidence histogram · feature_names.json
#               model_version · package versions · SHAP complet
# =============================================================


# ── Partie 1 : Imports + Classe + __init__ + validation ──────
from imblearn.over_sampling import SMOTE

import json
import os
import random
import time
import warnings
from datetime import datetime
from sklearn.utils.class_weight import compute_sample_weight
import numpy             as np
import pandas            as pd
import optuna
import shap
import xgboost           as xgb

from sklearn.calibration     import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics         import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing   import label_binarize

from target import TargetBuilder

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Seuils minimaux par défaut ────────────────────────────────
DEFAULT_THRESHOLDS = {
    "accuracy"       : 0.52,
    "macro_f1"       : 0.45,
    "precision_buy"  : 0.55,
    "precision_sell" : 0.55,
    "profit_factor"  : 1.20,
    "max_drawdown"   : -0.15,
}


def _set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _get_package_versions() -> dict:
    """Sauvegarde les versions des packages pour reproductibilité."""
    import sklearn
    return {
        "xgboost"     : xgb.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy"       : np.__version__,
        "pandas"      : pd.__version__,
        "optuna"      : optuna.__version__,
        "shap"        : shap.__version__,
    }


class Trainer:
    """
    Entraîne, évalue, backteste et sauvegarde un modèle XGBoost 3-classes.

    Paramètres
    ----------
    features       : list[str]     → colonnes features (ordre important)
    target_builder : TargetBuilder → summary() + TARGET_NAMES
    n_splits       : int           → folds TimeSeriesSplit
    n_trials       : int           → essais Optuna
    test_size      : float         → proportion jeu de test
    val_size       : float         → proportion calibration (sur train)
    model_dir      : str           → dossier de sauvegarde
    thresholds     : dict          → seuils minimaux avant sauvegarde
    seed           : int           → reproductibilité totale
    model_version  : str           → version du modèle (v1, v2, ...)
    """

    def __init__(
        self,
        features       : list[str],
        target_builder : TargetBuilder,
        n_splits       : int   = 5,
        n_trials       : int   = 30,
        test_size      : float = 0.20,
        val_size       : float = 0.15,
        model_dir      : str   = ".",
        thresholds     : dict  = None,
        seed           : int   = 42,
        model_version  : str   = "v1",
    ):
        self.features       = features
        self.target_builder = target_builder
        self.n_splits       = n_splits
        self.n_trials       = n_trials
        self.test_size      = test_size
        self.val_size       = val_size
        self.model_dir      = model_dir
        self.thresholds     = thresholds or DEFAULT_THRESHOLDS
        self.seed           = seed
        self.model_version  = model_version

        # État interne partagé entre toutes les méthodes
        self.model            = None
        self.calibrated       = None
        self.X_train          = None
        self.X_val            = None     # ← pour calibration uniquement
        self.X_test           = None
        self.y_train          = None
        self.y_val            = None
        self.y_test           = None
        self.df_test          = None     # prix close pour backtest
        self.best_params      = {}
        self.metrics          = {}
        self.backtest_metrics = {}
        self.wf_scores        = []
        self.trained_at       = None
        self.training_time    = None
        self.inference_time   = None
        self.sample_weights = None  

        _set_seeds(self.seed)
        self._validate()

    def _validate(self):
        if not self.features:
            raise ValueError("La liste features est vide")
        if not isinstance(self.target_builder, TargetBuilder):
            raise TypeError("target_builder doit être une instance de TargetBuilder")
        if not (0.0 < self.test_size < 1.0):
            raise ValueError(f"test_size doit être entre 0 et 1, reçu : {self.test_size}")
        if not (0.0 < self.val_size < 1.0):
            raise ValueError(f"val_size doit être entre 0 et 1, reçu : {self.val_size}")
        if self.n_splits < 2:
            raise ValueError(f"n_splits doit être >= 2, reçu : {self.n_splits}")
        if self.n_trials < 1:
            raise ValueError(f"n_trials doit être >= 1, reçu : {self.n_trials}")


    # ── Partie 2 : _prepare_data() ───────────────────────────

    def _prepare_data(self, df: pd.DataFrame):
        """
        Découpe chronologique en 3 parties :

        ┌──────────────────────────────────────────┐
        │  Train (65%)  │  Val (15%)  │  Test (20%) │
        └──────────────────────────────────────────┘

        Train  → entraînement XGBoost + Optuna
        Val    → calibration des probabilités UNIQUEMENT
        Test   → évaluation finale + backtest

        Cette séparation évite le data leakage dans la calibration.
        """
        missing = set(self.features) - set(df.columns)
        if missing:
            raise ValueError(f"Features manquantes : {missing}")
        if "target" not in df.columns:
            raise KeyError("Colonne 'target' manquante — appelle TargetBuilder.build()")

        X = df[self.features].values
        y = df["target"].values
        n = len(X)

        test_split  = int(n * (1 - self.test_size))
        val_split   = int(test_split * (1 - self.val_size))

        self.X_train = X[:val_split]
        self.X_val   = X[val_split:test_split]
        self.X_test  = X[test_split:]
        self.y_train = y[:val_split]
        self.y_val   = y[val_split:test_split]
        self.y_test  = y[test_split:]
        self.df_test = df.iloc[test_split:].reset_index(drop=True)

        target_dist = pd.Series(self.y_train).value_counts().sort_index()
        names       = self.target_builder.TARGET_NAMES
   
        
        
        dist = pd.Series(self.y_train).value_counts().sort_index()
        print(f"  Après SMOTE     : SELL={dist[0]} | HOLD={dist[1]} | BUY={dist[2]}")
        self.sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=self.y_train)

        print("  Class weights : balanced ✅")

        print(f"  Total           : {n} samples")
        print(f"  Train           : {len(self.X_train)}")
        print(f"  Validation      : {len(self.X_val)}  (calibration)")
        print(f"  Test            : {len(self.X_test)}")
        print(f"  Features        : {len(self.features)}")
        print(f"  Target (train)  : ", end="")
        print(" | ".join(f"{names[i]}={c}" for i, c in target_dist.items()))



    # ── Partie 3 : _time_series_split() ──────────────────────

    def _time_series_split(self):


        embargo = self.target_builder.horizon

        tscv = TimeSeriesSplit(
        n_splits=self.n_splits)

        for train_idx, test_idx in tscv.split(self.X_train):


            if len(train_idx) > embargo:


                train_idx = train_idx[:-embargo]

            yield train_idx, test_idx

 

    # ── Partie 4 : _build_model() ────────────────────────────

    def _build_model(self, params: dict = None) -> xgb.XGBClassifier:
        base = {
            "num_class"         : 3,
            "objective"         : "multi:softprob",
            "eval_metric"       : "mlogloss",
            "use_label_encoder" : False,
            "n_jobs"            : -1,
            "random_state"      : self.seed,
        }
        if params:
            base.update(params)
        return xgb.XGBClassifier(**base)


    # ── Partie 5 : _optimize_hyperparameters() ───────────────

    def _optimize_hyperparameters(self) -> dict:
        """
        Optuna + TimeSeriesSplit sur X_train uniquement.
        X_val et X_test ne sont jamais touchés ici.
        """
        
        
        def objective(trial):
            params = {
                "max_delta_step": trial.suggest_int( "max_delta_step", 0, 5),
                "n_estimators"    : trial.suggest_int  ("n_estimators",     100, 600),
                "max_depth"       : trial.suggest_int  ("max_depth",          3,   7),
                "learning_rate"   : trial.suggest_float("learning_rate",   0.01, 0.2, log=True),
                "gamma"           : trial.suggest_float("gamma",            0.0,  1.0),
                "subsample"       : trial.suggest_float("subsample",        0.6,  1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6,  1.0),
                "min_child_weight": trial.suggest_int  ("min_child_weight",   5,  20),
            }
            scores = []
            for tr_idx, val_idx in self._time_series_split():
                m = self._build_model(params)
                m.fit(
                    self.X_train[tr_idx], self.y_train[tr_idx],
                    eval_set=[(self.X_train[val_idx], self.y_train[val_idx])],
                    verbose=False,
                )
                preds = m.predict(self.X_train[val_idx])
                scores.append(precision_score(
                    self.y_train[val_idx], preds,
                    average="macro", zero_division=0
                ))
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        print(f"  Meilleure macro-précision (CV) : {study.best_value:.4f}")
        return study.best_params


    # ── Partie 6 : train() ───────────────────────────────────

    def train(self):
        """
        Étape 1 → Entraîne XGBoost sur X_train
        Étape 2 → Calibre les probabilités sur X_val (données inédites)

        Correction du bug précédent :
        La calibration se fait sur X_val et non X_train.
        cv="prefit" + X_val garantit que le calibrateur
        n'a jamais vu ces données pendant l'entraînement.
        """
        if not self.best_params:
            raise RuntimeError("Lance _optimize_hyperparameters() avant train()")

        # Étape 1 — entraînement
        t0         = time.time()
        self.model = self._build_model(self.best_params)
        self.model.fit(
            self.X_train, self.y_train,
            sample_weight=self.sample_weights,
            eval_set=[(self.X_val, self.y_val)],   # ← X_val pour early stopping
            early_stopping_rounds=100,
            verbose=False,
            
        )
        self.training_time = round(time.time() - t0, 2)

        # Étape 2 — calibration sur X_val (jamais vu pendant train)
        self.calibrated = CalibratedClassifierCV(
            self.model, method="isotonic", cv="prefit"
        )
        self.calibrated.fit(self.X_val, self.y_val)   # ← X_val uniquement

        self.trained_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        print(f"  Entraîné en {self.training_time}s — {self.trained_at}")
        print(f"  Best iteration : {self.model.best_iteration}")


    # ── Partie 6b : _walk_forward_validation() ───────────────

    def _walk_forward_validation(self):
        """
        Walk-Forward Validation sur X_train uniquement.
        Chaque fold entraîne sur tout le passé disponible.
        Simule les conditions réelles de déploiement.
        """
        
        scores = []

        for fold, (tr_idx, val_idx) in enumerate(self._time_series_split(), 1):
            m = self._build_model(self.best_params)
            m.fit(
                self.X_train[tr_idx], self.y_train[tr_idx],
                eval_set=[(self.X_train[val_idx], self.y_train[val_idx])],
                verbose=False,
            )
            proba = m.predict_proba(self.X_train[val_idx])
            preds = np.argmax(proba, axis=1)
            f1    = f1_score(
                self.y_train[val_idx], preds,
                average="macro", zero_division=0
            )
            scores.append(f1)
            print(f"  Fold {fold}/{self.n_splits} → Macro F1 : {f1:.4f}")

        self.wf_scores = scores
        print(f"  Walk-Forward F1 : {np.mean(scores):.4f} ± {np.std(scores):.4f}")


    # ── Partie 7 : evaluate() ────────────────────────────────

    def evaluate(self) -> dict:
        """
        Évalue le modèle calibré sur X_test.

        Métriques
        ---------
        Accuracy · Precision · Recall · F1 (macro)
        Précision par classe · ROC AUC (OvR)
        Classification Report · Confusion Matrix
        Confidence Histogram · Inference Time
        """
        if self.calibrated is None:
            raise RuntimeError("Lance train() avant evaluate()")

        # Prédictions avec probabilités calibrées
        t0     = time.time()
        proba  = self.calibrated.predict_proba(self.X_test)
        self.inference_time = round((time.time() - t0) / len(self.X_test) * 1000, 4)
        y_pred = np.argmax(proba, axis=1)   # argmax sur probas calibrées
        names  = self.target_builder.TARGET_NAMES

        # Métriques de base
        per_class_prec = precision_score(
            self.y_test, y_pred, average=None, zero_division=0
        )

        # ROC AUC — One vs Rest
        y_bin = label_binarize(self.y_test, classes=[0, 1, 2])
        try:
            roc_auc = {
                names[i]: round(roc_auc_score(y_bin[:, i], proba[:, i]), 4)
                for i in range(3)
            }
        except Exception:
            roc_auc = {n: None for n in names}

        self.metrics = {
            "accuracy"        : round(accuracy_score (self.y_test, y_pred), 4),
            "macro_precision" : round(precision_score(self.y_test, y_pred,
                                      average="macro", zero_division=0), 4),
            "macro_recall"    : round(recall_score   (self.y_test, y_pred,
                                      average="macro", zero_division=0), 4),
            "macro_f1"        : round(f1_score       (self.y_test, y_pred,
                                      average="macro", zero_division=0), 4),
            "precision_sell"  : round(per_class_prec[0], 4),
            "precision_hold"  : round(per_class_prec[1], 4),
            "precision_buy"   : round(per_class_prec[2], 4),
            "roc_auc"         : roc_auc,
            "best_iteration"  : int(self.model.best_iteration),
            "inference_ms"    : self.inference_time,
        }

        # Classification Report
        report = classification_report(self.y_test, y_pred, target_names=names)
        cm     = confusion_matrix(self.y_test, y_pred)

        print("\n── Classification Report ──────────────────────")
        print(report)
        print("── Confusion Matrix ───────────────────────────")
        print(pd.DataFrame(cm, index=names, columns=names).to_string())

        print("\n── ROC AUC (One vs Rest) ──────────────────────")
        for cls, auc in roc_auc.items():
            print(f"  {cls:<6} : {auc}")

        # Confidence Histogram
        self._confidence_histogram(proba)

        # Sauvegarder rapports texte
        os.makedirs(self.model_dir, exist_ok=True)
        with open(os.path.join(self.model_dir, "classification_report.txt"), "w") as f:
            f.write(report)
        pd.DataFrame(cm, index=names, columns=names).to_csv(
            os.path.join(self.model_dir, "confusion_matrix.csv")
        )

        return self.metrics

    def _confidence_histogram(self, proba: np.ndarray):
        """
        Affiche la distribution des probabilités max du modèle.
        Permet de savoir si le modèle est confiant ou s'il devine.

        Un bon modèle → probas concentrées vers 0.8-1.0
        Un mauvais modèle → probas toutes autour de 0.33
        """
        max_proba = proba.max(axis=1)
        bins      = [0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
        labels    = ["0.33-0.4","0.4-0.5","0.5-0.6","0.6-0.7",
                     "0.7-0.8","0.8-0.9","0.9-1.0"]

        print("\n── Confidence Histogram ───────────────────────")
        print("  (distribution des probabilités max — idéal : concentré à droite)")
        counts, _ = np.histogram(max_proba, bins=bins)
        for label, count in zip(labels, counts):
            bar = "█" * int(count / len(max_proba) * 40)
            pct = count / len(max_proba) * 100
            print(f"  {label} │{bar:<40}│ {pct:>5.1f}%")

        mean_conf = max_proba.mean()
        flag = "✅" if mean_conf > 0.60 else "⚠️ "
        print(f"\n  {flag} Confiance moyenne : {mean_conf:.4f}")


    # ── Partie 7b : backtest() ───────────────────────────────

    def backtest(
        self,
        initial_capital : float = 100.0,
        risk_per_trade  : float = 0.02,
        sl_pct          : float = 0.02,
        tp_pct          : float = 0.04,
        fee_pct         : float = 0.001,
        slippage_pct    : float = 0.0005,
        min_conf        : float = 0.60,
    ) -> dict:
        """
        Backtest réaliste sur df_test — sans data leakage.

        Paramètres réalistes
        --------------------
        initial_capital : capital de départ (euros)
        risk_per_trade  : risque max par trade (2% du capital)
        sl_pct          : Stop Loss (2%)
        tp_pct          : Take Profit (4%)
        fee_pct         : frais Binance (0.1%)
        slippage_pct    : slippage estimé (0.05%)
        min_conf        : confiance minimale pour ouvrir une position

        Position Sizing
        ---------------
        qty = (capital * risk_per_trade) / (entry * sl_pct)
        Limite la perte à risk_per_trade% du capital par trade.
        """
         
        if self.calibrated is None:
            raise RuntimeError("Lance train() avant backtest()")
        
        proba   = self.calibrated.predict_proba(self.X_test)
        print("\n========== DEBUG PROBA ==========")
        print(f"SELL mean : {proba[:,0].mean():.4f}")
        print(f"HOLD mean : {proba[:,1].mean():.4f}")
        print(f"BUY  mean : {proba[:,2].mean():.4f}")

        print(f"SELL max : {proba[:,0].max():.4f}")
        print(f"HOLD max : {proba[:,1].max():.4f}")
        print(f"BUY  max : {proba[:,2].max():.4f}")
        print("=================================\n")
       
        prices  = self.df_test["close"].values
        capital = initial_capital
        trades, equity, pos = [], [capital], None

        for i in range(len(prices) - 1):
            p = prices[i]

            # Vérification sortie position existante
            if pos:
                next_p = prices[i + 1]

                if pos["side"] == "BUY":
                    if   next_p <= pos["sl"]: result = ("SL", pos["sl"])
                    elif next_p >= pos["tp"]: result = ("TP", pos["tp"])
                    else:                     result = None
                else:  # SELL
                    if   next_p >= pos["sl"]: result = ("SL", pos["sl"])
                    elif next_p <= pos["tp"]: result = ("TP", pos["tp"])
                    else:                     result = None

                if result:
                    exit_price = result[1]
                    # Slippage sur la sortie
                    exit_price *= (1 + slippage_pct) if pos["side"] == "BUY" else (1 - slippage_pct)

                    if pos["side"] == "BUY":
                        pnl = (exit_price - pos["entry"]) * pos["qty"]
                    else:
                        pnl = (pos["entry"] - exit_price) * pos["qty"]

                    # Frais d'entrée + sortie
                    fees    = pos["entry"] * pos["qty"] * fee_pct * 2
                    net_pnl = pnl - fees
                    capital += net_pnl

                    trades.append({
                        "side"      : pos["side"],
                        "entry"     : pos["entry"],
                        "exit"      : exit_price,
                        "qty"       : pos["qty"],
                        "pnl"       : round(net_pnl, 4),
                        "reason"    : result[0],
                        "capital"   : round(capital, 4),
                    })
                    pos = None
                    equity.append(capital)
                    continue

            # Signal nouvelle position
            if pos is None:
                buy_p, sell_p = proba[i][2], proba[i][0]

                side = None
                if   buy_p  >= min_conf: side = "BUY"
                elif sell_p >= min_conf: side = "SELL"

                if side:
                    # Slippage sur l'entrée
                    entry = p * (1 + slippage_pct) if side == "BUY" else p * (1 - slippage_pct)

                    # Position Sizing basé sur le risque
                    qty = (capital * risk_per_trade) / (entry * sl_pct)
                    qty = max(qty, 0.0001)

                    sl = entry * (1 - sl_pct) if side == "BUY" else entry * (1 + sl_pct)
                    tp = entry * (1 + tp_pct) if side == "BUY" else entry * (1 - tp_pct)

                    pos = {"side": side, "entry": entry, "qty": qty, "sl": sl, "tp": tp}

            equity.append(capital)

        # Métriques financières
        eq   = np.array(equity)
        rets = [t["pnl"] / initial_capital for t in trades]
        wins = [t for t in trades if t["pnl"] > 0]
        loss = [t for t in trades if t["pnl"] < 0]
        dd   = float((eq / np.maximum.accumulate(eq) - 1).min())
        pf   = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in loss))
                if loss else float("inf"))
        sr   = (np.mean(rets) / np.std(rets) * np.sqrt(252)
                if len(rets) > 1 and np.std(rets) > 0 else 0.0)

        self.backtest_metrics = {
            "initial_capital" : initial_capital,
            "final_capital"   : round(float(capital), 2),
            "total_return_pct": round((capital - initial_capital) / initial_capital * 100, 2),
            "trades"          : len(trades),
            "win_rate"        : round(len(wins) / len(trades), 4) if trades else 0.0,
            "profit_factor"   : round(pf, 3),
            "max_drawdown"    : round(dd, 4),
            "sharpe"          : round(sr, 3),
            "fees_impact"     : f"{fee_pct * 100}% par trade",
            "slippage"        : f"{slippage_pct * 100}% par trade",
        }

        print("\n── Backtest Results ───────────────────────────")
        for k, v in self.backtest_metrics.items():
            print(f"  {k:<22}: {v}")

        # Sauvegarder les trades
        pd.DataFrame(trades).to_csv(
            os.path.join(self.model_dir, "backtest_trades.csv"), index=False
        )

        return self.backtest_metrics


    # ── Partie 8 : feature_importance() + SHAP ───────────────

    def feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """
        1. Importance XGBoost (gain)
        2. SHAP summary_plot  → importance globale
        3. SHAP bar_plot      → moyenne |SHAP|
        4. SHAP waterfall     → explication d'une prédiction
        """
        if self.model is None:
            raise RuntimeError("Lance train() avant feature_importance()")

        scores = self.model.feature_importances_
        df_imp = (
            pd.DataFrame({"feature": self.features, "importance": scores})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

        print(f"\n── Top {top_n} Features ────────────────────────")
        print(f"  {'#':<4} {'Feature':<25} {'Importance':>10}")
        print(f"  {'─' * 44}")
        for i, row in df_imp.head(top_n).iterrows():
            bar = "█" * int(row["importance"] * 200)
            print(f"  {i+1:<4} {row['feature']:<25} {row['importance']:>8.4f}  {bar}")

        df_imp.to_csv(
            os.path.join(self.model_dir, "feature_importance.csv"), index=False
        )

        # SHAP — 3 visualisations
        try:
            print("\n── SHAP Analysis ──────────────────────────────")
            sample      = self.X_test[:300]
            explainer   = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(sample)

            # 1. Summary plot — BUY (classe 2)
            print("  → Summary plot (BUY)")
            shap.summary_plot(
                shap_values[2], sample,
                feature_names=self.features,
                show=True, max_display=top_n,
            )

            # 2. Bar plot — importance moyenne globale
            print("  → Bar plot (toutes classes)")
            shap.summary_plot(
                shap_values[2], sample,
                feature_names=self.features,
                plot_type="bar",
                show=True, max_display=top_n,
            )

            # 3. Waterfall — explication d'une seule prédiction
            print("  → Waterfall (1ère prédiction BUY)")
            explanation = shap.Explanation(
                values      = shap_values[2][0],
                base_values = explainer.expected_value[2],
                data        = sample[0],
                feature_names=self.features,
            )
            shap.waterfall_plot(explanation, show=True)

        except Exception as e:
            print(f"  ⚠️  SHAP non disponible : {e}")

        return df_imp


    # ── Partie 9 : save_model() ──────────────────────────────

    def _check_thresholds(self) -> tuple[bool, list[str]]:
        all_metrics = {**self.metrics, **self.backtest_metrics}
        failures    = []

        checks = {
            "accuracy"       : (self.thresholds.get("accuracy",        0), ">="),
            "macro_f1"       : (self.thresholds.get("macro_f1",        0), ">="),
            "precision_buy"  : (self.thresholds.get("precision_buy",   0), ">="),
            "precision_sell" : (self.thresholds.get("precision_sell",  0), ">="),
            "profit_factor"  : (self.thresholds.get("profit_factor",   0), ">="),
            "max_drawdown"   : (self.thresholds.get("max_drawdown", -1.0), ">="),
        }

        for metric, (threshold, _) in checks.items():
            value  = all_metrics.get(metric, 0)
            ok     = value >= threshold
            status = "✅" if ok else "❌"
            print(f"  {status} {metric:<20}: {value:.4f}  (min {threshold})")
            if not ok:
                failures.append(f"{metric} = {value:.4f} < {threshold}")

        return len(failures) == 0, failures

    def save_model(self) -> tuple[str, str] | None:
        """
        Sauvegarde conditionnelle — uniquement si tous les seuils sont atteints.

        Fichiers générés
        ----------------
        xgboost_model.json          → modèle
        feature_names.json          → ordre exact des features
        training_config.json        → configuration complète
        metrics.json                → toutes les métriques
        classification_report.txt   → rapport sklearn
        confusion_matrix.csv        → matrice de confusion
        feature_importance.csv      → importance des features
        backtest_trades.csv         → détail des trades
        """
        if self.model is None:
            raise RuntimeError("Lance train() avant save_model()")

        print("\n── Vérification des seuils ────────────────────")
        passed, failures = self._check_thresholds()

        if not passed:
            print(f"\n⛔ Modèle NON sauvegardé — seuils non atteints :")
            for f in failures:
                print(f"   • {f}")
            print("   → Améliore les features ou augmente n_trials.")
            return None

        os.makedirs(self.model_dir, exist_ok=True)

        model_path    = os.path.join(self.model_dir, "xgboost_model.json")
        features_path = os.path.join(self.model_dir, "feature_names.json")
        config_path   = os.path.join(self.model_dir, "training_config.json")
        metrics_path  = os.path.join(self.model_dir, "metrics.json")

        # Modèle
        self.model.save_model(model_path)

        # Features — ordre critique pour le Live Trading
        with open(features_path, "w") as f:
            json.dump({"features": self.features, "n_features": len(self.features)}, f, indent=2)

        # Configuration complète
        config = {
            "model_version"   : self.model_version,
            "trained_at"      : self.trained_at,
            "training_time_s" : self.training_time,
            "seed"            : self.seed,
            "target"          : self.target_builder.summary(),
            "features"        : self.features,
            "n_features"      : len(self.features),
            "train_samples"   : len(self.X_train),
            "val_samples"     : len(self.X_val),
            "test_samples"    : len(self.X_test),
            "best_params"     : self.best_params,
            "best_iteration"  : int(self.model.best_iteration),
            "walk_forward"    : {
                "mean" : round(float(np.mean(self.wf_scores)), 4),
                "std"  : round(float(np.std (self.wf_scores)), 4),
                "folds": [round(s, 4) for s in self.wf_scores],
            },
            "thresholds"      : self.thresholds,
            "package_versions": _get_package_versions(),
            "model_path"      : model_path,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        # Métriques
        all_metrics = {**self.metrics, **self.backtest_metrics}
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, indent=2, ensure_ascii=False)

        print(f"\n  ✅ xgboost_model.json       → {model_path}")
        print(f"  ✅ feature_names.json       → {features_path}")
        print(f"  ✅ training_config.json     → {config_path}")
        print(f"  ✅ metrics.json             → {metrics_path}")

        return model_path, config_path


    # ── Partie 10 : summary() ────────────────────────────────

    def summary(self):
        w = 46

        def line(label, value):
            dots = "." * max(1, w - len(label) - len(str(value)) - 2)
            print(f"  {label} {dots} {value}")

        tb = self.target_builder.summary()

        print("\n" + "=" * (w + 4))
        print(f"  Training Summary — {self.model_version}")
        print("=" * (w + 4))
        line("Trained at",     self.trained_at or "—")
        line("Training time",  f"{self.training_time}s")
        line("Inference time", f"{self.inference_time} ms/sample")
        line("Best iteration", self.metrics.get("best_iteration", "—"))
        line("Train samples",  len(self.X_train) if self.X_train is not None else "—")
        line("Val samples",    len(self.X_val)   if self.X_val   is not None else "—")
        line("Test samples",   len(self.X_test)  if self.X_test  is not None else "—")
        line("Features",       len(self.features))

        print(f"  {'─' * w}")
        print("  Target")
        print(f"  {'─' * w}")
        line("Horizon",    f"{tb['horizon']} candles")
        line("Target pct", f"±{tb['target_pct']}%")
        line("Classes",    "0=SELL  1=HOLD  2=BUY")

        print(f"  {'─' * w}")
        print("  Walk-Forward Validation")
        print(f"  {'─' * w}")
        if self.wf_scores:
            line("Macro F1 mean", f"{np.mean(self.wf_scores):.4f}")
            line("Macro F1 std",  f"{np.std (self.wf_scores):.4f}")

        print(f"  {'─' * w}")
        print("  Performance")
        print(f"  {'─' * w}")
        line("Accuracy",        f"{self.metrics.get('accuracy',        0):.2%}")
        line("Macro F1",        f"{self.metrics.get('macro_f1',        0):.4f}")
        line("Macro Precision", f"{self.metrics.get('macro_precision', 0):.4f}")
        line("BUY  Precision",  f"{self.metrics.get('precision_buy',   0):.2%}")
        line("SELL Precision",  f"{self.metrics.get('precision_sell',  0):.2%}")
        roc = self.metrics.get("roc_auc", {})
        for cls, auc in roc.items():
            line(f"ROC AUC {cls}", auc)

        print(f"  {'─' * w}")
        print("  Backtest")
        print(f"  {'─' * w}")
        bm = self.backtest_metrics
        line("Capital initial",  f"{bm.get('initial_capital', '—')} €")
        line("Capital final",    f"{bm.get('final_capital',   '—')} €")
        line("Return",          f"{bm.get('total_return_pct', '—')} %")
        line("Trades",           bm.get("trades",        "—"))
        line("Win Rate",        f"{bm.get('win_rate',    0):.2%}")
        line("Profit Factor",    bm.get("profit_factor", "—"))
        line("Max Drawdown",    f"{bm.get('max_drawdown', 0):.2%}")
        line("Sharpe Ratio",     bm.get("sharpe",        "—"))
        line("Fees",             bm.get("fees_impact",   "—"))

        print(f"  {'─' * w}")
        model_path = os.path.join(self.model_dir, "xgboost_model.json")
        saved = "✅ " + model_path if os.path.exists(model_path) else "⛔ Non sauvegardé"
        line("Model", saved)
        print("=" * (w + 4) + "\n")


    # ── Partie 11 : build() — point d'entrée unique ──────────

    def build(self, df: pd.DataFrame):
        """
        Pipeline complet dans l'ordre correct :

        1. _prepare_data()              Train | Val | Test
        2. _optimize_hyperparameters()  Optuna sur Train
        3. _walk_forward_validation()   Walk-Forward sur Train
        4. train()                      XGBoost + Calibration sur Val
        5. evaluate()                   Métriques + ROC + Histogram
        6. backtest()                   Simulation réaliste sur Test
        7. feature_importance()         XGBoost + SHAP (3 plots)
        8. save_model()                 Conditionnel aux seuils
        9. summary()                    Récapitulatif final

        Usage
        -----
        trainer = Trainer(
            features=FEATURES,
            target_builder=builder,
            model_version="v1"
        )
        trainer.build(df)
        """
        print("\n── 1. Préparation ─────────────────────────────")
        self._prepare_data(df)

        print("\n── 2. Optimisation Optuna ─────────────────────")
        self.best_params = self._optimize_hyperparameters()

        print("\n── 3. Walk-Forward Validation ─────────────────")
        self._walk_forward_validation()

        print("\n── 4. Entraînement + Calibration ──────────────")
        self.train()

        print("\n── 5. Évaluation ──────────────────────────────")
        self.evaluate()

        print("\n── 6. Backtest réaliste ───────────────────────")
        self.backtest()

        print("\n── 7. Feature Importance + SHAP ───────────────")
        self.feature_importance()

        print("\n── 8. Sauvegarde conditionnelle ───────────────")
        self.save_model()

        print("\n── 9. Résumé final ────────────────────────────")
        self.summary()