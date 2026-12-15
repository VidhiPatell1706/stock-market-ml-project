"""
Data Cleaning Module for Stock Market ML Project.
-------------------------------------------------
Transforms raw scraped market data into a pristine, structured dataset.
Implements:
1. Column standardization (snake_case)
2. UTC/Timezone date normalization
3. Strict chronological sorting
4. Duplicate trade-date resolution
5. Safe missing-value handling without future-leakage
6. Explicit numeric type conversion
7. Removal of corrupted/anomalous bars
8. Index resetting and optional processed CSV export
"""

from typing import Optional
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import PROCESSED_DATA_DIR
from src.logger import logger


def clean_stock_data(df: pd.DataFrame, ticker: str = "STOCK", save_processed: bool = True) -> pd.DataFrame:
    """
    Cleans, validates types, sorts, and normalizes a raw market DataFrame.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw market DataFrame.
    ticker : str
        Stock ticker identifier used for naming saved artifacts.
    save_processed : bool
        Whether to export the cleaned CSV to data/processed/.

    Returns:
    --------
    pd.DataFrame
        Pristine DataFrame with columns:
        ['trade_date', 'open_price', 'high_price', 'low_price', 'close_price', 'volume']
    """
    logger.info(f"Starting data cleaning pipeline for {ticker} (initial rows: {len(df)})...")
    cleaned = df.copy()

    # 1. Column Name Normalization
    column_mapping = {
        "Date": "trade_date",
        "date": "trade_date",
        "Datetime": "trade_date",
        "Open": "open_price",
        "open": "open_price",
        "High": "high_price",
        "high": "high_price",
        "Low": "low_price",
        "low": "low_price",
        "Close": "close_price",
        "close": "close_price",
        "Volume": "volume",
        "volume": "volume"
    }
    cleaned = cleaned.rename(columns=column_mapping)

    # 2. Date Conversion & Timezone Stripping
    # Strip any intraday timestamps or timezone offsets to ensure pure calendar dates (YYYY-MM-DD)
    cleaned["trade_date"] = pd.to_datetime(cleaned["trade_date"], errors="coerce")
    initial_null_dates = cleaned["trade_date"].isna().sum()
    if initial_null_dates > 0:
        logger.warning(f"Dropping {initial_null_dates} rows with unparseable dates.")
        cleaned = cleaned.dropna(subset=["trade_date"])

    cleaned["trade_date"] = cleaned["trade_date"].dt.tz_localize(None).dt.floor("D")

    # 3. Chronological Sorting
    cleaned = cleaned.sort_values(by="trade_date", ascending=True)

    # 4. Duplicate Handling
    duplicate_count = cleaned.duplicated(subset=["trade_date"]).sum()
    if duplicate_count > 0:
        logger.warning(f"Found and removing {duplicate_count} duplicate trade dates (keeping latest entry).")
        cleaned = cleaned.drop_duplicates(subset=["trade_date"], keep="last")

    # 5. Explicit Numeric Conversion
    numeric_cols = ["open_price", "high_price", "low_price", "close_price", "volume"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 6. Missing Value Handling
    # In financial time series, backward filling (bfill) causes future leakage.
    # We drop any records that have missing OHLCV values rather than inventing synthetic prices.
    null_rows = cleaned[numeric_cols].isna().any(axis=1).sum()
    if null_rows > 0:
        logger.warning(f"Dropping {null_rows} rows containing NaN/null price or volume fields.")
        cleaned = cleaned.dropna(subset=numeric_cols)

    # 7. Invalid Record Filtering
    # Filter out non-positive prices, negative volume, or OHLC geometric violations
    valid_mask = (
        (cleaned["open_price"] > 0) &
        (cleaned["high_price"] > 0) &
        (cleaned["low_price"] > 0) &
        (cleaned["close_price"] > 0) &
        (cleaned["volume"] >= 0) &
        (cleaned["high_price"] >= cleaned["low_price"]) &
        (cleaned["high_price"] >= cleaned["open_price"]) &
        (cleaned["high_price"] >= cleaned["close_price"]) &
        (cleaned["low_price"] <= cleaned["open_price"]) &
        (cleaned["low_price"] <= cleaned["close_price"])
    )
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        logger.warning(f"Dropping {invalid_count} corrupted/anomalous price rows failing OHLC constraints.")
        cleaned = cleaned[valid_mask]

    # 8. Index Resetting
    cleaned = cleaned.reset_index(drop=True)

    # Ensure clean standard columns
    output_cols = ["trade_date", "open_price", "high_price", "low_price", "close_price", "volume"]
    cleaned = cleaned[output_cols].copy()

    # 9. Optionally Persist Processed Data
    if save_processed:
        sanitized_ticker = ticker.replace(".", "_")
        processed_path = PROCESSED_DATA_DIR / f"{sanitized_ticker}_cleaned.csv"
        cleaned.to_csv(processed_path, index=False)
        logger.info(f"Cleaned dataset saved locally to: {processed_path} ({len(cleaned)} records)")

    logger.info(f"Data cleaning complete for {ticker}. Final clean records: {len(cleaned)}.")
    return cleaned


if __name__ == "__main__":
    from src.data_collection import fetch_stock_data
    raw = fetch_stock_data()
    clean = clean_stock_data(raw)
    print("Clean Data Sample:")
    print(clean.head())
    print("\nClean Data Summary:")
    print(clean.describe())
