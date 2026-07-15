"""
============================================================
features.py
============================================================

Professional Feature Engineering Pipeline
-----------------------------------------

This module is responsible ONLY for feature engineering.

Responsibilities
----------------
✔ Validate OHLCV data
✔ Create technical indicators
✔ Generate machine learning features
✔ Keep feature registry automatically updated
✔ Return a clean dataframe ready for training

This module NEVER downloads data.
This module NEVER trains the model.

Project
-------
BTC/USDT AI Trading Bot
"""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import ta

warnings.filterwarnings("ignore")


class FeatureBuilder:
    """
    Professional Feature Engineering Pipeline.

    Input
    -----
    Clean OHLCV dataframe

    Output
    ------
    DataFrame containing every generated feature.

    Expected columns
    ----------------
    timestamp
    open
    high
    low
    close
    volume
    """

    def __init__(self) -> None:

        # Automatic registry of every generated feature
        self.feature_groups: Dict[str, List[str]] = {
            "price": [],
            "trend": [],
            "momentum": [],
            "volatility": [],
            "volume": [],
            "regime": [],
            "session": [],
        }

        self.features: List[str] = []

    # ==========================================================
    # Validation
    # ==========================================================

    def _validate_dataframe(
        self,
        df: pd.DataFrame
    ) -> None:
        """
        Validate the input dataframe before creating features.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        required_columns = [

            "open",
            "high",
            "low",
            "close",
            "volume",
        ]


        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns : {missing}"
            )

        if len(df) < 250:
            raise ValueError(
                "Not enough candles to compute indicators."
            )

        numeric_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

        for column in numeric_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        if not isinstance(df.index, pd.DatetimeIndex):
           
           raise TypeError(
        "DataFrame index must be a DatetimeIndex."
    )

    # ==========================================================
    # Main Pipeline
    # ==========================================================

    def build(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Complete Feature Engineering Pipeline.
        """

        data = df.copy()

        self._validate_dataframe(data)

        # Reset feature registry

        self.feature_groups = {
            "price": [],
            "trend": [],
            "momentum": [],
            "volatility": [],
            "volume": [],
            "regime": [],
            "session": [],
        }

        self.features = []

        # ==============================
        # Feature Generation
        # ==============================

        data = self._price_features(data)

        # Partie 3
        data = self._trend_features(data)

        # Partie 4
        data = self._momentum_features(data)

        # Partie 5
        data = self._volatility_features(data)

        # Partie 6
        data = self._volume_features(data)

        # Partie 7
        data = self._market_regime_features(data)

        # Partie 8
        data = self._session_features(data)

        # ==============================
        # Final Cleaning
        # ==============================

        data.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True,
        )

        data.dropna(inplace=True)



        # ==============================
        # Automatic feature list
        # ==============================

        for group in self.feature_groups.values():
            self.features.extend(group)

        return data
        # ==========================================================
    # Price Features
    # ==========================================================

    def _price_features(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Price-based Features.

        These features describe the recent behaviour
        of price and candle structure.
        """

        # ==========================================
        # Percentage Returns
        # ==========================================

        for period in [1, 2, 4, 8, 12, 24]:

            column = f"return_{period}"

            df[column] = df["close"].pct_change(period)

            self.feature_groups["price"].append(column)

        # ==========================================
        # Log Returns
        # ==========================================

        for period in [1, 4, 24]:

            column = f"log_return_{period}"

            df[column] = np.log(
                df["close"] /
                df["close"].shift(period)
            )

            self.feature_groups["price"].append(column)

        # ==========================================
        # Candle Body
        # ==========================================

        df["body_size"] = (
            df["close"] - df["open"]
        ) / df["open"]

        self.feature_groups["price"].append(
            "body_size"
        )

        # ==========================================
        # Upper Shadow
        # ==========================================

        df["upper_shadow"] = (
            df["high"]
            - np.maximum(
                df["open"],
                df["close"]
            )
        ) / df["close"]

        self.feature_groups["price"].append(
            "upper_shadow"
        )

        # ==========================================
        # Lower Shadow
        # ==========================================

        df["lower_shadow"] = (
            np.minimum(
                df["open"],
                df["close"]
            )
            - df["low"]
        ) / df["close"]

        self.feature_groups["price"].append(
            "lower_shadow"
        )

        # ==========================================
        # Candle Range
        # ==========================================

        df["candle_range"] = (
            df["high"] - df["low"]
        ) / df["close"]

        self.feature_groups["price"].append(
            "candle_range"
        )

        # ==========================================
        # Candle Direction
        # ==========================================

        df["bullish_candle"] = (
            df["close"] > df["open"]
        ).astype(int)

        self.feature_groups["price"].append(
            "bullish_candle"
        )

        # ==========================================
        # Close Position Inside Candle
        # ==========================================

        denominator = (
            df["high"] - df["low"]
        ).replace(0, np.nan)

        df["close_position"] = (
            df["close"] - df["low"]
        ) / denominator

        self.feature_groups["price"].append(
            "close_position"
        )

        # ==========================================
        # Typical Price
        # ==========================================

        df["typical_price"] = (
            df["high"]
            + df["low"]
            + df["close"]
        ) / 3

        self.feature_groups["price"].append(
            "typical_price"
        )

        # ==========================================
        # Opening Gap
        # ==========================================

        df["gap"] = (
            df["open"]
            - df["close"].shift(1)
        ) / df["close"].shift(1)

        self.feature_groups["price"].append(
            "gap"
        )

        return df
    
    def _trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        TREND FEATURES
        ============================================================

        Décrit la tendance du marché.

        Ces variables permettent au modèle de savoir :

        • tendance haussière
        • tendance baissière
        • force de la tendance
        • distance par rapport aux moyennes

        ============================================================
        """

        # ==========================
        # EMA
        # ==========================

        df["ema_9"] = ta.trend.ema_indicator(
            close=df["close"],
            window=9
        )

        df["ema_21"] = ta.trend.ema_indicator(
            close=df["close"],
            window=21
        )

        df["ema_50"] = ta.trend.ema_indicator(
            close=df["close"],
            window=50
        )

        # ==========================
        # MACD
        # ==========================

        df["macd"] = ta.trend.macd(df["close"])

        df["macd_signal"] = ta.trend.macd_signal(
            df["close"]
        )

        df["macd_diff"] = (
            df["macd"]
            - df["macd_signal"]
        )

        # ==========================
        # Distance au prix
        # ==========================

        df["dist_ema9"] = (
            (df["close"] - df["ema_9"])
            / df["ema_9"]
        )

        df["dist_ema21"] = (
            (df["close"] - df["ema_21"])
            / df["ema_21"]
        )

        df["dist_ema50"] = (
            (df["close"] - df["ema_50"])
            / df["ema_50"]
        )

        # ==========================
        # Force de tendance
        # ==========================

        df["trend_strength"] = (
            (df["ema_9"] - df["ema_50"])
            / df["ema_50"]
        )
        df["ema_100"]      = ta.trend.ema_indicator(df["close"], 100)
        df["ema_200"]      = ta.trend.ema_indicator(df["close"], 200)
        df["dist_ema100"]  = (df["close"] - df["ema_100"]) / df["ema_100"]
        df["dist_ema200"]  = (df["close"] - df["ema_200"]) / df["ema_200"]

    # ADX — قوة الترند (مهم جداً)
       
        df["adx"]          = ta.trend.adx(df["high"], df["low"], df["close"], window=14)
        df["adx_pos"]      = ta.trend.adx_pos(df["high"], df["low"], df["close"], window=14)
        df["adx_neg"]      = ta.trend.adx_neg(df["high"], df["low"], df["close"], window=14)
        df["adx_diff"]     = df["adx_pos"] - df["adx_neg"]   # +DI - -DI


        return df
    
    def _momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        MOMENTUM FEATURES
        ============================================================

        Détecte la vitesse du marché.

        Ces indicateurs montrent si :

        • les acheteurs dominent
        • les vendeurs dominent
        • le mouvement accélère
        • le mouvement ralentit

        ============================================================
        """

        # ==========================
        # RSI
        # ==========================

        df["rsi"] = ta.momentum.rsi(
            close=df["close"],
            window=14
        )

        # pente RSI

        df["rsi_slope"] = df["rsi"].diff(3)

        # ==========================
        # Stochastic
        # ==========================

        df["stoch_k"] = ta.momentum.stoch(
            high=df["high"],
            low=df["low"],
            close=df["close"]
        )

        df["stoch_d"] = ta.momentum.stoch_signal(
            high=df["high"],
            low=df["low"],
            close=df["close"]
        )

        # ==========================
        # CCI
        # ==========================

        df["cci"] = ta.trend.cci(
            high=df["high"],
            low=df["low"],
            close=df["close"]
        )

        # ==========================
        # ROC
        # ==========================

        df["roc"] = ta.momentum.roc(
            close=df["close"],
            window=10
        )

        # ==========================
        # Williams %R
        # ==========================

        df["williams_r"] = ta.momentum.williams_r(
            high=df["high"],
            low=df["low"],
            close=df["close"],
            lbp=14
        )

        return df
    
    def _volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        VOLATILITY FEATURES
        ============================================================

        Mesure la volatilité du marché.

        Le modèle apprend notamment :

        • si le marché est calme
        • si le marché explose
        • si les bandes de Bollinger sont serrées
        • où se trouve le prix dans les bandes

        ============================================================
        """

        # ==========================================================
        # ATR
        # ==========================================================

        df["atr"] = ta.volatility.average_true_range(
            high=df["high"],
            low=df["low"],
            close=df["close"],
            window=14
        )

        # ATR rapporté au prix

        df["atr_ratio"] = (
            df["atr"] /
            df["close"]
        )

        # ==========================================================
        # Bollinger Bands
        # ==========================================================

        df["bb_high"] = ta.volatility.bollinger_hband(
            close=df["close"],
            window=20,
            window_dev=2
        )

        df["bb_low"] = ta.volatility.bollinger_lband(
            close=df["close"],
            window=20,
            window_dev=2
        )

        df["bb_middle"] = ta.volatility.bollinger_mavg(
            close=df["close"],
            window=20
        )

        # largeur des bandes

        df["bb_width"] = ta.volatility.bollinger_wband(
            close=df["close"],
            window=20,
            window_dev=2
        )

        # position du prix entre les bandes

        df["bb_position"] = ta.volatility.bollinger_pband(
            close=df["close"],
            window=20,
            window_dev=2
        )
            # ATR Percentile — هل التقلب عالٍ أم منخفض تاريخياً؟
        df["atr_pct_rank"] = df["atr_ratio"].rolling(100).rank(pct=True)

    # Rolling Volatility — انحراف معياري للعوائد
        df["volatility_24"] = df["return_1"].rolling(24).std()
        df["volatility_48"] = df["return_1"].rolling(48).std()

        return df
    
    def _volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        VOLUME FEATURES
        ============================================================

        Analyse la participation des acheteurs
        et des vendeurs.

        Permet au modèle de détecter :

        • volume anormal
        • cassure avec volume
        • accumulation
        • distribution

        ============================================================
        """

        # ==========================================================
        # Moyenne mobile du volume
        # ==========================================================

        volume_ma = (
            df["volume"]
            .rolling(window=20)
            .mean()
        )

        # ==========================================================
        # Ratio du volume
        # ==========================================================

        df["volume_ratio"] = (
            df["volume"] /
            volume_ma
        )

        # ==========================================================
        # Spike de volume
        # ==========================================================

        df["volume_spike"] = (
            df["volume_ratio"] > 2.0
        ).astype(int)

        # ==========================================================
        # On Balance Volume
        # ==========================================================

        df["obv"] = ta.volume.on_balance_volume(
            close=df["close"],
            volume=df["volume"]
        )

        # pente de l'OBV

        df["obv_slope"] = (
            df["obv"]
            .diff(5)
        )
       # VWAP يومي — أهم مؤشر للمؤسسات
        df["vwap"]          = ta.volume.volume_weighted_average_price(
                              df["high"], df["low"], df["close"], df["volume"],
                              window=14
                          )
        df["dist_vwap"]     = (df["close"] - df["vwap"]) / df["vwap"]
        df["above_vwap"]    = (df["close"] > df["vwap"]).astype(int)

        return df
    
    def _market_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        MARKET REGIME FEATURES
        ============================================================

        Détermine dans quel type de marché
        nous sommes.

        Le modèle peut ainsi distinguer :

        • tendance forte
        • marché range
        • marché volatil
        • marché calme

        ============================================================
        """

        # ==========================================================
        # Trend Strength
        # ==========================================================

        df["trend_strength"] = (
            (df["ema_9"] - df["ema_50"])
            / df["ema_50"]
        )

        # ==========================================================
        # Marché en range ?
        # ==========================================================

        bb_average = (
            df["bb_width"]
            .rolling(window=20)
            .mean()
        )

        df["is_ranging"] = (
            df["bb_width"] < (bb_average * 0.70)
        ).astype(int)

        # ==========================================================
        # Prix au-dessus EMA50 ?
        # ==========================================================

        df["bull_trend"] = (
            df["close"] > df["ema_50"]
        ).astype(int)

        # ==========================================================
        # EMA9 au-dessus EMA21 ?
        # ==========================================================

        df["ema_cross"] = (
            df["ema_9"] > df["ema_21"]
        ).astype(int)

        return df
    
    def _session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ============================================================
        MARKET SESSIONS
        ============================================================

        Convertit les heures UTC en variables
        utilisables par le modèle.

        ============================================================
        """

        hours = df.index.hour

        df["hour"] = hours
        df["day_of_week"] = df.index.dayofweek
        df["month"] = df.index.month
        # Session Asie
        df["session_asia"] = (
            (hours >= 0) &
            (hours < 8)
        ).astype(int)

        # Session Londres
        df["session_london"] = (
            (hours >= 8) &
            (hours < 16)
        ).astype(int)

        # Session New York
        df["session_ny"] = (
            (hours >= 13) &
            (hours < 21)
        ).astype(int)

        # Chevauchement Londres / NY
        df["overlap"] = (
            df["session_london"] &
            df["session_ny"]
        ).astype(int)

        return df

    ####################################################################
    # FEATURES UTILISÉES PAR LE MODÈLE
    ####################################################################

    @staticmethod
    def get_features() -> list[str]:
        """
        Liste officielle des variables
        utilisées par XGBoost.

        Si une nouvelle feature est ajoutée,
        elle doit être ajoutée ici.
        """

        return [
    # Returns
    "return_1", "return_4", "return_24",

    # Trend
    "ema_9", "ema_21", "ema_50", "ema_100", "ema_200",
    "macd", "macd_signal", "macd_diff",
    "dist_ema9", "dist_ema21", "dist_ema50",
    "dist_ema100", "dist_ema200",

    # ADX — neww
    "adx", "adx_pos", "adx_neg", "adx_diff",

    # Momentum
    "rsi", "rsi_slope", "stoch_k", "stoch_d",
    "cci", "roc", "williams_r",

    # Volatility
    "atr", "atr_ratio", "atr_pct_rank",
    "bb_width", "bb_position",
    "volatility_24", "volatility_48",

    # Volume + VWAP — new
    "volume_ratio", "volume_spike",
    "obv", "obv_slope",
    "dist_vwap", "above_vwap",

    # Regime
    "trend_strength", "is_ranging",
    "bull_trend", "ema_cross",

    # Sessions
     "hour", "day_of_week", "month",
    "session_asia", "session_london",
    "session_ny", "overlap",  ]
    