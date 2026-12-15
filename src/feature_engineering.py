"""
Feature Engineering Module for Stock Market ML Project.
-------------------------------------------------------
Computes financial and technical indicators for direction classification:
- Daily Returns
- Simple Moving Averages (SMA 10, 20, 50)
- Exponential Moving Averages (EMA 10, 20)
- Rolling Historical Volatility (20-day std of daily returns)
- Relative Strength Index (RSI 14)
- Normalized Volume Change
- Next-Trading-Day Direction Target (1 = UP, 0 = DOWN)

Includes safe separation between training dataset preparation (dropping the last NaN target)
and latest feature extraction for forward-looking inference.
"""

from typing import Tuple, List
import pandas as pd
import numpy as np

from src.config import (
    SMA_WINDOWS, EMA_WINDOWS, VOLATILITY_WINDOW, RSI_WINDOW,
    FEATURE_COLUMNS, TARGET_COLUMN
)
from src.logger import logger


def calculate_rsi(series: pd.Series, period: int = RSI_WINDOW) -> pd.Series:
    """
    Calculates the 14-period Relative Strength Index (RSI) using Wilder's smoothing.

    Mathematics:
    ------------
    1. delta = Close_t - Close_{t-1}
    2. gain = max(delta, 0)
    3. loss = max(-delta, 0)   (Note: loss is always a positive quantity representing downward movement)
    4. avg_gain = exponential moving average of gains with alpha = 1 / period
    5. avg_loss = exponential moving average of losses with alpha = 1 / period
    6. RS = avg_gain / avg_loss
    7. RSI = 100 - (100 / (1 + RS))

    Interpretation:
    - RSI < 30: Conventionally viewed as potentially oversold.
    - RSI > 70: Conventionally viewed as potentially overbought.
    """
    delta = series.diff()

    # Isolate upward price movements (gains) and downward price movements (losses)
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Wilder's exponential smoothing (alpha = 1 / period)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # Prevent division by zero: keep warm-up rows as NaN; set ceiling 100 when avg_loss == 0
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    zero_loss_mask = avg_gain.notna() & (avg_loss == 0)
    rsi = rsi.where(~zero_loss_mask, np.where(avg_gain == 0, 50.0, 100.0))

    return rsi


def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all technical features and the binary classification target.

    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned market data containing ['trade_date', 'open_price', 'high_price', 'low_price', 'close_price', 'volume']

    Returns:
    --------
    pd.DataFrame
        DataFrame with computed indicators and target.
    """
    logger.info("Computing financial features and technical indicators...")
    data = df.copy()

    # Ensure chronological order
    data = data.sort_values(by="trade_date", ascending=True).reset_index(drop=True)

    # 1. Daily Return: (Close_t - Close_{t-1}) / Close_{t-1}
    data["daily_return"] = data["close_price"].pct_change()

    # 2. Simple Moving Averages (SMA)
    # Measures the unweighted arithmetic mean over rolling windows (10, 20, 50 days)
    for window in SMA_WINDOWS:
        data[f"sma_{window}"] = data["close_price"].rolling(window=window).mean()

    # 3. Exponential Moving Averages (EMA)
    # Gives exponentially greater weight to recent prices, reacting faster than SMA
    for window in EMA_WINDOWS:
        data[f"ema_{window}"] = data["close_price"].ewm(span=window, adjust=False).mean()

    # 4. Rolling Volatility
    # 20-day rolling standard deviation of daily returns
    data["volatility"] = data["daily_return"].rolling(window=VOLATILITY_WINDOW).std()

    # 5. Relative Strength Index (RSI 14)
    data["rsi"] = calculate_rsi(data["close_price"], period=RSI_WINDOW)

    # 6. Volume Change (Sanitize inf from zero-volume days)
    data["volume_change"] = data["volume"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 7. Next-Trading-Day Direction Target
    # 1 if Next Day Close > Today's Close, 0 otherwise
    # shift(-1) looks forward 1 trading day to construct the supervised learning label
    # Note: The very last row will have Target = NaN because tomorrow has not occurred yet.
    next_close = data["close_price"].shift(-1)
    data[TARGET_COLUMN] = (next_close > data["close_price"]).astype(float)
    # Restore NaN on the last row where next_close is unknown
    if len(data) > 0:
        data.loc[data.index[-1], TARGET_COLUMN] = np.nan

    logger.info(f"Feature engineering completed. Generated {len(FEATURE_COLUMNS)} features.")
    return data


def prepare_ml_dataset(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares the historical feature dataset for model training and out-of-sample evaluation:
    - Drops initial rows that have NaNs due to rolling window calculations (e.g. SMA 50).
    - Drops the final row where the next-day target is unknown.
    - Ensures target is cleanly cast to int (0 or 1).

    Parameters:
    -----------
    features_df : pd.DataFrame
        Output of calculate_features.

    Returns:
    --------
    pd.DataFrame
        Complete training/evaluation dataset with zero missing values.
    """
    # Exclude initial warm-up period (maximum rolling window = 50)
    # and exclude the last row (target = NaN)
    valid_mask = features_df[FEATURE_COLUMNS].notna().all(axis=1) & features_df[TARGET_COLUMN].notna()
    ml_df = features_df[valid_mask].copy()
    ml_df[TARGET_COLUMN] = ml_df[TARGET_COLUMN].astype(int)

    logger.info(f"Prepared ML dataset: {len(ml_df)} complete feature-target observations.")
    return ml_df


def get_latest_inference_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts the most recent feature record (today's close and indicators)
    to generate tomorrow's forward-looking prediction.

    Returns:
    --------
    pd.DataFrame
        Single-row DataFrame with all required model features.
    """
    latest_row = features_df.iloc[[-1]].copy()
    
    # Check if latest row has any NaN in features
    if latest_row[FEATURE_COLUMNS].isna().any().any():
        # Fallback to last valid row if latest row is missing some rolling values
        valid_rows = features_df.dropna(subset=FEATURE_COLUMNS)
        if not valid_rows.empty:
            latest_row = valid_rows.iloc[[-1]].copy()

    return latest_row
