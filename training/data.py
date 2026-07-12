"""
===========================================================
data.py
===========================================================

Professional data acquisition module for BTC/USDT.

Responsibilities
----------------
- Connect to Binance using CCXT
- Download OHLCV candles
- Validate raw market data
- Clean missing or corrupted values
- Return a production-ready DataFrame

This module is intentionally responsible ONLY for data
collection and preprocessing.

Feature engineering, target generation and model training
are implemented in their own dedicated modules.

Author : Amine
Project : BTC/USDT XGBoost Trading Bot
"""

from __future__ import annotations

from typing import Optional

import warnings

import ccxt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class DataFetcher:
    """
    Professional Binance data loader.

    Parameters
    ----------
    symbol : str
        Trading pair.

    timeframe : str
        Candle timeframe.

    limit : int
        Number of candles to download.

    exchange_name : str
        Exchange supported by CCXT.

    enable_rate_limit : bool
        Enable CCXT rate limiter.
    """

    def __init__(
        self,
        symbol: str = "BTC/USDT",
        timeframe: str = "1h",
        limit: int = 50000,
        exchange_name: str = "binance",
        enable_rate_limit: bool = True,
    ) -> None:

        self.symbol = symbol
        self.timeframe = timeframe
        self.limit = limit

        self.exchange = getattr(ccxt, exchange_name)(
            {
                "enableRateLimit": enable_rate_limit,
            }
        )
        self.exchange.load_markets()

        self.required_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

        self.numeric_columns = [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    def fetch(self) -> pd.DataFrame:


        print("=" * 60)
        print("Downloading market data...")
        print(f"Exchange  : Binance")
        print(f"Symbol    : {self.symbol}")
        print(f"Timeframe : {self.timeframe}")
        print(f"Limit     : {self.limit}")
        print("=" * 60)

        try:


            candles = []

            timeframe_ms = self.exchange.parse_timeframe(self.timeframe) * 1000

            since = (
                self.exchange.milliseconds()
              - self.limit * timeframe_ms)
            
            while len(candles) < self.limit:

                batch = self.exchange.fetch_ohlcv(

                  symbol=self.symbol,
                  timeframe=self.timeframe,
                   since=since,
                 limit=min(1000, self.limit - len(candles)),)

                if not batch:
                   break

                candles.extend(batch)

                since = batch[-1][0] + timeframe_ms
            
            print(f"Requested candles  : {self.limit:,}")
            print(f"Downloaded candles : {len(candles):,}")

            if len(candles) < self.limit:
                print("WARNING: Exchange returned fewer candles than requested.")
 
        except ccxt.NetworkError as e:

            raise ConnectionError(
                f"Network error while downloading data:\n{e}"
            )

        except ccxt.ExchangeError as e:

            raise RuntimeError(
                f"Exchange error:\n{e}"
            )

        except Exception as e:

            raise RuntimeError(
                f"Unexpected error:\n{e}"
            )

        if candles is None or len(candles) == 0:

            raise RuntimeError(
                "No candles returned from Binance."
            )
        candles = candles[-self.limit:]
        df = pd.DataFrame(
            candles,
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ],
        )

        # Timestamp

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit="ms",
            utc=True,
        )

        # Numeric conversion

        for column in self.numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        # Index

        df.set_index(
            "timestamp",
            inplace=True,
        )

        # Sort chronologically

        df.sort_index(inplace=True)

        print(f"Downloaded candles : {len(df):,}")
        print(f"First candle       : {df.index[0]}")
        print(f"Last candle        : {df.index[-1]}")

        print("Download completed successfully.\n")

        return df
    

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate downloaded OHLCV data.

        Validation performed
        --------------------
        1. Required columns exist
        2. Datetime index
        3. Index is unique
        4. No empty dataframe
        5. Numeric columns
        6. Positive prices
        7. High >= Open/Close
        8. Low <= Open/Close
        9. High >= Low
        10. Non-negative volume

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Same dataframe if validation succeeds.

        Raises
        ------
        ValueError
            If one validation rule fails.
        """

        if df.empty:
            raise ValueError("DataFrame is empty.")

        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                "Index must be a pandas DatetimeIndex."
            )

        missing_columns = [
            column
            for column in self.required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        duplicated = df.index.duplicated().sum()

        if duplicated > 0:
            raise ValueError(
                f"{duplicated} duplicated timestamps detected."
            )

        for column in self.numeric_columns:

            if not pd.api.types.is_numeric_dtype(df[column]):
                raise TypeError(
                    f"Column '{column}' must be numeric."
                )

        if (df["close"] <= 0).any():
            raise ValueError(
                "Close price contains zero or negative values."
            )

        if (df["open"] <= 0).any():
            raise ValueError(
                "Open price contains zero or negative values."
            )

        if (df["high"] <= 0).any():
            raise ValueError(
                "High price contains zero or negative values."
            )

        if (df["low"] <= 0).any():
            raise ValueError(
                "Low price contains zero or negative values."
            )

        if (df["volume"] < 0).any():
            raise ValueError(
                "Negative volume detected."
            )

        if (df["high"] < df["low"]).any():
            raise ValueError(
                "Some candles have High < Low."
            )

        if (df["high"] < df["open"]).any():
            raise ValueError(
                "Some candles have High < Open."
            )

        if (df["high"] < df["close"]).any():
            raise ValueError(
                "Some candles have High < Close."
            )

        if (df["low"] > df["open"]).any():
            raise ValueError(
                "Some candles have Low > Open."
            )

        if (df["low"] > df["close"]).any():
            raise ValueError(
                "Some candles have Low > Close."
            )

        print("=" * 60)
        print("Data validation completed successfully.")
        print(f"Rows    : {len(df):,}")
        print(f"Columns : {len(df.columns)}")
        print("=" * 60)
        print()

        return df
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean validated market data.

        Cleaning pipeline
        -----------------
        1. Sort by timestamp
        2. Remove duplicate rows
        3. Replace +/- infinity
        4. Forward fill OHLC prices
        5. Fill missing volume with 0
        6. Drop remaining missing values
        7. Reset data types

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Clean dataframe ready for feature engineering.
        """

        print("=" * 60)
        print("Cleaning market data...")
        print("=" * 60)

        df = df.copy()

        initial_rows = len(df)

        # -------------------------------------------------
        # Sort chronologically
        # -------------------------------------------------

        df.sort_index(inplace=True)

        # -------------------------------------------------
        # Remove duplicated timestamps
        # -------------------------------------------------

        duplicated = df.index.duplicated().sum()

        if duplicated > 0:

            df = df.loc[~df.index.duplicated(keep="first")]

            print(f"Removed duplicated timestamps : {duplicated}")

        # -------------------------------------------------
        # Replace infinities
        # -------------------------------------------------

        inf_count = np.isinf(df[self.numeric_columns]).sum().sum()

        if inf_count > 0:

            df.replace(
                [np.inf, -np.inf],
                np.nan,
                inplace=True,
            )

            print(f"Infinite values replaced : {inf_count}")

        # -------------------------------------------------
        # Forward Fill OHLC
        # -------------------------------------------------

        ohlc = [
            "open",
            "high",
            "low",
            "close",
        ]

        before = df[ohlc].isna().sum().sum()

        df[ohlc] = df[ohlc].ffill()

        after = df[ohlc].isna().sum().sum()

        if before > after:

            print(f"OHLC missing values fixed : {before-after}")

        # -------------------------------------------------
        # Volume
        # -------------------------------------------------

        volume_nan = df["volume"].isna().sum()

        if volume_nan > 0:

            df["volume"] = df["volume"].fillna(0)

            print(f"Volume missing values fixed : {volume_nan}")

        # -------------------------------------------------
        # Drop remaining NaN
        # -------------------------------------------------

        before_drop = len(df)

        df.dropna(inplace=True)

        removed = before_drop - len(df)

        if removed > 0:

            print(f"Rows removed : {removed}")

        # -------------------------------------------------
        # Force float64
        # -------------------------------------------------

        for column in self.numeric_columns:

            df[column] = df[column].astype(np.float64)

        print()
        

        print("Cleaning completed successfully.")

        print(f"Initial rows : {initial_rows:,}")

        print(f"Final rows   : {len(df):,}")

        print("=" * 60)
        print()

        return df
    
    def get_data(self) -> pd.DataFrame:
        """
        Complete data pipeline.

        Pipeline
        --------
            Download
                ↓
            Validate
                ↓
            Clean
                ↓
            Return clean DataFrame

        Returns
        -------
        pd.DataFrame
            Clean and validated OHLCV data.
        """

        df = self.fetch()

        df = self.validate(df)

        df = self.clean(df)

        return df