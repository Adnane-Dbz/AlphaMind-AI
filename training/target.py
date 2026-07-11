# =============================================================
# target.py
# Responsabilité unique : créer le label pour XGBoost
# Classes : 0=SELL  1=HOLD  2=BUY
# =============================================================

# ── Partie 1 : Imports + Classe + __init__ + validation ──────

import pandas as pd



class TargetBuilder:
    """
    Construit le label 3-classes pour le modèle XGBoost.

    Paramètres
    ----------
    horizon    : int   → nombre de bougies dans le futur
    target_pct : float → seuil de variation en % pour BUY/SELL
    """

    SELL = 0
    HOLD = 1
    BUY  = 2

    TARGET_NAMES = ["SELL", "HOLD", "BUY"]   # index 0 / 1 / 2

    def __init__(self, horizon: int = 4, target_pct: float = 0.5):
        self.horizon    = horizon
        self.target_pct = target_pct
        self._validate()

    def _validate(self):
        if not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError(
                f"horizon doit être un entier >= 1, reçu : {self.horizon}"
            )
        if not (0.0 < self.target_pct < 100.0):
            raise ValueError(
                f"target_pct doit être entre 0 et 100, reçu : {self.target_pct}"
            )

    def _check_columns(self, df: pd.DataFrame):
        required = {"close"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")


    # ── Partie 2 : make_target() ─────────────────────────────

    def _make_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcule la variation future et crée le label.

        future_change = (close[t+horizon] - close[t]) / close[t] * 100

        > +target_pct  → BUY  (2)
        < -target_pct  → SELL (0)
        entre les deux → HOLD (1)

        ⚠️  shift(-horizon) crée des NaN sur les dernières lignes
             → _clean_dataset() les supprime ensuite
        """
        self._check_columns(df)
        df = df.copy()

        future_close  = df["close"].shift(-self.horizon)
        future_change = (future_close - df["close"]) / df["close"] * 100

        target = pd.Series(self.HOLD, index=df.index, dtype=int)
        target[future_change >  self.target_pct] = self.BUY
        target[future_change < -self.target_pct] = self.SELL

        df["target"]        = target
        df["future_change"] = future_change   # temporaire → supprimé dans _clean_dataset

        return df


    # ── Partie 3 : clean_dataset() ───────────────────────────

    def _clean_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Supprime les dernières lignes où le futur est inconnu.

        Sans ce nettoyage :
        - les NaN du shift(-horizon) deviennent HOLD par défaut
        - le modèle apprend sur des labels faux → data leakage

        Supprime aussi future_change (colonne de debug temporaire)
        et les éventuels NaN restants.
        """
        # Supprimer les lignes où le futur est inconnu
        df = df[df["future_change"].notna()].copy()

        # Supprimer la colonne de debug
        if "future_change" in df.columns:
            df.drop(columns=["future_change"], inplace=True)

        # Supprimer les NaN restants
        df = df.dropna()

        return df


    # ── Partie 4 : class_distribution() + get_target_names() ─

    def class_distribution(self, df: pd.DataFrame) -> pd.Series:
        """
        Affiche la distribution des classes.
        Utile pour détecter un déséquilibre fort avant l'entraînement.
        """
        if "target" not in df.columns:
            raise KeyError("Colonne 'target' manquante — appelle build() d'abord")

        dist = (df["target"].value_counts().reindex([0,1,2], fill_value=0))
        total = len(df)

        print("📊 Distribution des classes :")
        print(f"  {'Classe':<8} {'Nom':<6} {'Count':>6}  {'%':>6}")
        print(f"  {'─' * 30}")
        for cls, count in dist.items():
            pct = count / total * 100
            print(f"  {cls:<8} {self.TARGET_NAMES[cls]:<6} {count:>6}  {pct:>5.1f}%")

        ratios = dist / total
        if ratios.max() > 0.70:
            print("⚠️  Déséquilibre fort détecté — envisage class_weight ou SMOTE")
        else:
            print("✅ Distribution acceptable")

        return dist

    @staticmethod
    def get_target_names() -> list[str]:
        """Retourne les noms des classes dans l'ordre des indices."""
        return TargetBuilder.TARGET_NAMES

    def summary(self) -> dict:
        """
        Retourne la configuration du TargetBuilder.
        Utilisé par trainer.py pour afficher un récapitulatif propre.

        Exemple d'affichage dans trainer.py :
        ──────────────────────────────
        Target configuration
        ──────────────────────────────
        Horizon    : 4 candles
        Target     : ±0.5%
        Classes    : 0=SELL  1=HOLD  2=BUY
        """
        return {
            "horizon_candles": self.horizon,
            "target_pct": self.target_pct,
            "classes"   : {
                i: name for i, name in enumerate(self.TARGET_NAMES)
            }
        }


    # ── Point d'entrée unique ─────────────────────────────────

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Orchestration complète — appelle dans le bon ordre :
        1. _make_target()       → crée le label
        2. _clean_dataset()     → supprime le data leakage
        3. class_distribution() → affiche le diagnostic

        Usage
        -----
        builder = TargetBuilder(horizon=4, target_pct=0.5)
        df      = builder.build(df)
        """
        
        df = self._make_target(df)
        df = self._clean_dataset(df)
        self.class_distribution(df)

        
        return df.reset_index(drop=True)
    