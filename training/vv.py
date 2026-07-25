# ============================================================
# colab_train.ipynb — VERSION PRODUCTION
# Généré depuis extract_structure.py
# ============================================================
# Coller chaque bloc dans une cellule séparée dans Colab
# ============================================================


# ═══════════════════════════════════════════════════════════
# CELLULE 1 — Installation
# ═══════════════════════════════════════════════════════════




# ═══════════════════════════════════════════════════════════
# CELLULE 2 — Mount Google Drive + chemins
# ═══════════════════════════════════════════════════════════
"""
from google.colab import drive
drive.mount("/content/drive")

import sys, os

# ── Chemin vers ton projet sur Drive ────────────────────────
PROJECT_PATH = "/content/drive/MyDrive/tredg/training"
MODEL_DIR    = "/content/drive/MyDrive/tredg/models"

sys.path.append(PROJECT_PATH)
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"✅ Project path : {PROJECT_PATH}")
print(f"✅ Model dir    : {MODEL_DIR}")
print(f"✅ Files found  : {os.listdir(PROJECT_PATH)}")

"""
import sys
import os

# Racine du projet
BASE_DIR = os.path.abspath(".")

# Dossier contenant les modules Python
PROJECT_PATH = os.path.join(BASE_DIR, "training")

# Dossier où seront sauvegardés les modèles
MODEL_DIR = os.path.join(BASE_DIR, "models")

sys.path.append(PROJECT_PATH)
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"✅ Project path : {PROJECT_PATH}")
print(f"✅ Model dir    : {MODEL_DIR}")
print(f"✅ Files found  : {os.listdir(PROJECT_PATH)}")
# ═══════════════════════════════════════════════════════════
# CELLULE 3 — Imports depuis ta structure exacte
# ═══════════════════════════════════════════════════════════

# Extraits depuis extract_structure.py :
# DataFetcher  → data.py     → .get_data()
# FeatureBuilder → features.py → .build(df) · .get_features()
# TargetBuilder  → target.py  → .build(df) · .summary()
# Trainer        → trainer.py → .build(df)

from data     import DataFetcher
from features import FeatureBuilder
from target   import TargetBuilder
from trainer  import Trainer

print("✅ Tous les modules importés")


# ═══════════════════════════════════════════════════════════
# CELLULE 4 — Configuration globale
# ═══════════════════════════════════════════════════════════

CONFIG = {
    # DataFetcher
    "symbol"          : "BTC/USDT",
    "timeframe"       : "1h",
    "limit"           : 50000,
    "exchange"        : "binance",

    # TargetBuilder
    "horizon"         : 8,
    "target_pct"      : 1,

    # Trainer
    "n_splits"        : 5,
    "n_trials"        : 100,
    "test_size"       : 0.20,
    "val_size"        : 0.15,
    "seed"            : 42,
    "model_version"   : "v1",

    # Backtest
    "initial_capital" : 100.0,
    "risk_per_trade"  : 0.02,
    "sl_pct"          : 0.02,
    "tp_pct"          : 0.04,
    "fee_pct"         : 0.001,
    "slippage_pct"    : 0.0005,
    "min_conf"        : 0.60,

    # Seuils pour save_model()
    "thresholds": {
    "accuracy": 0.65,
    "macro_f1": 0.60,
    "precision_buy": 0.65,
    "precision_sell": 0.65,
    "profit_factor": 1.50,
    "max_drawdown": -0.15,}
}

print("✅ Configuration chargée")
for k, v in CONFIG.items():
    if k != "thresholds":
        print(f"   {k:<20}: {v}")
print(f"   {'thresholds':<20}: {CONFIG['thresholds']}")


# ═══════════════════════════════════════════════════════════
# CELLULE 5 — Étape 1 : DataFetcher
# ═══════════════════════════════════════════════════════════
#
# DataFetcher
#   .fetch()          → télécharge les candles
#   .validate(df)     → vérifie la qualité
#   .clean(df)        → nettoie les données
#   .get_data()       → orchestre les 3 (point d'entrée)
# ═══════════════════════════════════════════════════════════

fetcher = DataFetcher(
    symbol          = CONFIG["symbol"],
    timeframe       = CONFIG["timeframe"],
    limit           = CONFIG["limit"],
    exchange_name   = CONFIG["exchange"],
    enable_rate_limit = True,
)

df_raw = fetcher.get_data()

print(f"\n📊 Aperçu des données brutes :")
print(f"   Lignes     : {len(df_raw)}")
print(f"   Colonnes   : {list(df_raw.columns)}")
print(f"   De         : {df_raw.index[0]  if hasattr(df_raw.index[0],  '__str__') else df_raw.iloc[0,0]}")
print(f"   À          : {df_raw.index[-1] if hasattr(df_raw.index[-1], '__str__') else df_raw.iloc[-1,0]}")
df_raw.tail(3)


# ═══════════════════════════════════════════════════════════
# CELLULE 6 — Étape 2 : FeatureBuilder
# ═══════════════════════════════════════════════════════════
#
# FeatureBuilder
#   ._validate_dataframe(df)       → vérifie colonnes OHLCV
#   ._price_features(df)           → returns 1/4/12/24
#   ._trend_features(df)           → EMA 9/21/50 · MACD · dist
#   ._momentum_features(df)        → RSI · slope · Stoch · CCI
#   ._volatility_features(df)      → ATR · BB width · BB pct
#   ._volume_features(df)          → volume ratio · spike · OBV
#   ._market_regime_features(df)   → trend strength · is_ranging
#   ._session_features(df)         → London · NY · overlap
#   .build(df)                     → orchestre tout (point d'entrée)
#   .get_features()                → liste officielle des features
# ═══════════════════════════════════════════════════════════

engineer = FeatureBuilder()
df_feat  = engineer.build(df_raw)
FEATURES = engineer.get_features()

print(f"\n🔧 Features construites :")
print(f"   Lignes après build  : {len(df_feat)}")
print(f"   Nombre de features  : {len(FEATURES)}")
print(f"\n   Liste complète :")
for i, f in enumerate(FEATURES, 1):
    print(f"   {i:>2}. {f}")

df_feat[FEATURES].describe().round(4)


# ═══════════════════════════════════════════════════════════
# CELLULE 7 — Vérification : pas de NaN dans les features
# ═══════════════════════════════════════════════════════════

import pandas as pd

nan_check = df_feat[FEATURES].isnull().sum()
nan_cols  = nan_check[nan_check > 0]

if len(nan_cols) == 0:
    print("✅ Aucun NaN dans les features")
else:
    print(f"⚠️  {len(nan_cols)} colonnes avec NaN :")
    print(nan_cols)

print(f"\n   Shape final : {df_feat.shape}")


# ═══════════════════════════════════════════════════════════
# CELLULE 8 — Étape 3 : TargetBuilder
# ═══════════════════════════════════════════════════════════
#
# TargetBuilder
#   .__init__(horizon, target_pct)
#   ._validate()               → vérifie les paramètres
#   ._check_columns(df)        → vérifie colonne 'close'
#   ._make_target(df)          → crée label 0/1/2
#   ._clean_dataset(df)        → supprime data leakage
#   .class_distribution(df)   → diagnostic distribution
#   .get_target_names()        → ["SELL","HOLD","BUY"]
#   .summary()                 → config complète
#   .build(df)                 → point d'entrée unique
# ═══════════════════════════════════════════════════════════

builder = TargetBuilder(
    horizon    = CONFIG["horizon"],
    target_pct = CONFIG["target_pct"],
)

df_ready = builder.build(df_feat)

print(f"\n📋 Configuration target :")
import json
print(json.dumps(builder.summary(), indent=2))

print(f"\n📊 Shape final prêt pour entraînement : {df_ready.shape}")
df_ready[["close", "target"]].tail(5)


# ═══════════════════════════════════════════════════════════
# CELLULE 9 — Vérification finale avant entraînement
# ═══════════════════════════════════════════════════════════

import numpy as np

print("=" * 50)
print("  Vérification pré-entraînement")
print("=" * 50)

# Features présentes
missing_feat = [f for f in FEATURES if f not in df_ready.columns]
print(f"  Features manquantes  : {missing_feat if missing_feat else '✅ aucune'}")

# Target présent
print(f"  Colonne target       : {'✅ présente' if 'target' in df_ready.columns else '❌ manquante'}")

# NaN
total_nan = df_ready[FEATURES + ['target']].isnull().sum().sum()
print(f"  NaN total            : {'✅ 0' if total_nan == 0 else f'⚠️  {total_nan}'}")

# Distribution
dist = df_ready["target"].value_counts().sort_index()
names = builder.get_target_names()
print(f"\n  Distribution finale :")
for cls, count in dist.items():
    pct = count / len(df_ready) * 100
    print(f"    {names[cls]:<6} ({cls}) : {count:>5}  ({pct:.1f}%)")

# Déséquilibre
max_pct = dist.max() / len(df_ready)
if max_pct > 0.70:
    print(f"\n  ⚠️  Déséquilibre fort ({max_pct:.0%}) — considère class_weight")
else:
    print(f"\n  ✅ Distribution acceptable")

print(f"\n  Prêt pour Trainer.build() ✅")
print("=" * 50)


#POR CONFIRM  ═══════════════════════════════════════════════════════════
print("=" * 50)
print("Dataset Summary")
print("=" * 50)

print(f"Rows      : {len(df_ready):,}")
print(f"Features  : {len(FEATURES)}")
print(f"Target    : target")
print(df_ready["target"].value_counts(normalize=True).round(3))

# CELLULE 10 — Étape 4 : Trainer
# ═══════════════════════════════════════════════════════════
#
# Trainer.__init__(
#     features, target_builder, n_splits, n_trials,
#     test_size, val_size, model_dir, thresholds,
#     seed, model_version
# )
#
# .build(df) orchestre dans l'ordre :
#   1. _prepare_data()             Train | Val | Test
#   2. _optimize_hyperparameters() Optuna sur X_train
#   3. _walk_forward_validation()  Walk-Forward sur X_train
#   4. train()                     XGBoost + Calibration sur X_val
#   5. evaluate()                  Métriques + ROC + Histogram
#   6. backtest()                  Simulation réaliste sur X_test
#   7. feature_importance()        XGBoost + SHAP 3 plots
#   8. save_model()                Conditionnel aux seuils
#   9. summary()                   Récapitulatif final
# ═══════════════════════════════════════════════════════════

trainer = Trainer(
    features       = FEATURES,
    target_builder = builder,
    n_splits       = CONFIG["n_splits"],
    n_trials       = CONFIG["n_trials"],
    test_size      = CONFIG["test_size"],
    val_size       = CONFIG["val_size"],
    model_dir      = MODEL_DIR,
    thresholds     = CONFIG["thresholds"],
    seed           = CONFIG["seed"],
    model_version  = CONFIG["model_version"],
)

# Lance le pipeline complet
trainer.build(df_ready)


# ═══════════════════════════════════════════════════════════
# CELLULE 11 — Backtest avec paramètres personnalisés
# ═══════════════════════════════════════════════════════════
# (optionnel — si tu veux retester avec d'autres paramètres)
# ═══════════════════════════════════════════════════════════

bt_metrics = trainer.backtest(
    initial_capital = CONFIG["initial_capital"],
    risk_per_trade  = CONFIG["risk_per_trade"],
    sl_pct          = CONFIG["sl_pct"],
    tp_pct          = CONFIG["tp_pct"],
    fee_pct         = CONFIG["fee_pct"],
    slippage_pct    = CONFIG["slippage_pct"],
    min_conf        = CONFIG["min_conf"],
)

print(f"\n💰 Résultat sur {CONFIG['initial_capital']}€ :")
print(f"   Capital final   : {bt_metrics['final_capital']} €")
print(f"   Return          : {bt_metrics['total_return_pct']} %")
print(f"   Win Rate        : {bt_metrics['win_rate']:.2%}")
print(f"   Profit Factor   : {bt_metrics['profit_factor']}")
print(f"   Max Drawdown    : {bt_metrics['max_drawdown']:.2%}")
print(f"   Sharpe Ratio    : {bt_metrics['sharpe']}")


# ═══════════════════════════════════════════════════════════
# CELLULE 12 — Equity Curve
# ═══════════════════════════════════════════════════════════

import plotly.graph_objects as go
import pandas as pd
import os

trades_path = os.path.join(MODEL_DIR, "backtest_trades.csv")

if os.path.exists(trades_path):
    try:


        trades_df = pd.read_csv(trades_path)
    except pd.errors.EmptyDataError:

        print("⚠️ Aucun trade.")

    trades_df = pd.DataFrame()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y    = trades_df["capital"],
        mode = "lines",
        name = "Equity Curve",
        line = dict(color="#2196F3", width=2),
    ))
    fig.add_hline(
        y           = CONFIG["initial_capital"],
        line_dash   = "dash",
        line_color  = "gray",
        annotation_text = f"Capital initial {CONFIG['initial_capital']}€",
    )
    fig.update_layout(
        title      = f"Equity Curve — {CONFIG['model_version']}",
        xaxis_title= "Trades",
        yaxis_title= "Capital (€)",
        height     = 400,
    )
    fig.show()

    # Stats par side
    if "side" in trades_df.columns:
        print("\n📊 Performance par side :")
        print(trades_df.groupby("side")["pnl"].agg(["count","sum","mean"]).round(4))
else:
    print("⚠️  backtest_trades.csv introuvable — lance trainer.backtest() d'abord")



# ═══════════════════════════════════════════════════════════
# CELLULE 13 — Feature Importance (re-run isolé)
# ═══════════════════════════════════════════════════════════

df_imp = trainer.feature_importance(top_n=15)

# Visualisation Plotly
import plotly.express as px

fig = px.bar(
    df_imp.head(15),
    x     = "importance",
    y     = "feature",
    orientation = "h",
    title = "Top 15 Features — XGBoost Importance",
    color = "importance",
    color_continuous_scale = "Blues",
)
fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
fig.show()


# ═══════════════════════════════════════════════════════════
# CELLULE 14 — Vérification des fichiers sauvegardés
# ═══════════════════════════════════════════════════════════

import json

expected_files = [
    "xgboost_model.json",
    "feature_names.json",
    "training_config.json",
    "metrics.json",
    "classification_report.txt",
    "confusion_matrix.csv",
    "feature_importance.csv",
    "backtest_trades.csv",
]

print("📁 Fichiers sauvegardés dans :", MODEL_DIR)
print("=" * 50)

all_ok = True
for fname in expected_files:
    fpath = os.path.join(MODEL_DIR, fname)
    if os.path.exists(fpath):
        size = os.path.getsize(fpath)
        print(f"  ✅ {fname:<35} ({size:,} bytes)")
    else:
        print(f"  ❌ {fname:<35} MANQUANT")
        all_ok = False

print("=" * 50)

# Afficher training_config.json
config_path = os.path.join(MODEL_DIR, "training_config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        saved_config = json.load(f)
    print(f"\n📋 training_config.json :")
    print(json.dumps(saved_config, indent=2))


# ═══════════════════════════════════════════════════════════
# CELLULE 15 — Résumé final + download
# ═══════════════════════════════════════════════════════════




# ═══════════════════════════════════════════════════════════
# CELLULE 15 — Résumé final + download
# ═══════════════════════════════════════════════════════════
trainer.summary()

# ── Vérification des fichiers générés ───────────────────────
to_check = [
    "xgboost_model.json",
    "feature_names.json",
    "training_config.json",
    "metrics.json",
    "classification_report.txt",
    "confusion_matrix.csv",
    "feature_importance.csv",
]

print("\n📁 Fichiers générés :\n")

found = []
missing = []

for fname in to_check:
    fpath = os.path.join(MODEL_DIR, fname)

    if os.path.exists(fpath):
        found.append(fname)
        print(f"✅ {fname}")
        print(f"   {fpath}\n")
    else:
        missing.append(fname)
        print(f"❌ {fname} — introuvable\n")

print("=" * 60)
print(f"Fichiers trouvés : {len(found)}/{len(to_check)}")

if missing:
    print("\n⚠️  Fichiers manquants :")
    for f in missing:
        print(f"   • {f}")
else:
    print("\n✅ Tous les fichiers ont été sauvegardés.")
    print(f"📂 Emplacement : {MODEL_DIR}")

print("=" * 60)
 