"""
Data Validation Module for Stock Market ML Project.
---------------------------------------------------
Validates raw and ingested market data against integrity constraints:
- Column presence
- Data types & nullability
- OHLC geometric consistency (High >= Open, High >= Close, High >= Low, Low <= Open, Low <= Close)
- Non-negativity of prices and volumes
- Chronological ordering & duplicate timestamps
"""

from typing import Tuple, List, Dict, Any
import pandas as pd
import numpy as np
from src.logger import logger


class DataValidationError(Exception):
    """Custom exception raised when market data violates critical integrity rules."""
    pass


def validate_raw_data(df: pd.DataFrame, strict: bool = True) -> Tuple[bool, List[str]]:
    """
    Performs comprehensive data quality and financial integrity checks on market data.

    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame containing OHLCV price series.
    strict : bool
        If True and validation fails, raises DataValidationError.

    Returns:
    --------
    Tuple[bool, List[str]]
        (is_valid, list of warning/error descriptions)

    Raises:
    -------
    DataValidationError
        If critical checks fail and strict=True.
    """
    errors: List[str] = []

    # 1. Null / Empty Check
    if df is None or df.empty:
        errors.append("Dataset is completely empty or None.")
        if strict:
            raise DataValidationError(errors[-1])
        return False, errors

    # 2. Required Column Check
    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required market columns: {missing_cols}")

    if errors and strict:
        raise DataValidationError("; ".join(errors))

    # 3. Duplicate Dates Check
    null_dates = 0
    if "Date" in df.columns:
        date_series = pd.to_datetime(df["Date"], errors="coerce")
        null_dates = int(date_series.isna().sum())
        if null_dates > 0:
            errors.append(f"Found {null_dates} unparseable / null Date entries.")

        duplicate_dates = int(date_series.duplicated().sum())
        if duplicate_dates > 0:
            errors.append(f"Found {duplicate_dates} duplicate trade dates in raw data.")
    else:
        date_series = pd.Series(dtype="datetime64[ns]")

    # 4. Numeric Type & Missing Value Check
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    numeric_series_map: Dict[str, pd.Series] = {}
    for col in numeric_cols:
        if col in df.columns:
            num_s = pd.to_numeric(df[col], errors="coerce")
            numeric_series_map[col] = num_s
            null_count = int(num_s.isna().sum())
            if null_count > 0:
                errors.append(f"Column '{col}' contains {null_count} null or non-numeric values.")

    # 5. Non-Negativity Checks
    for col in ["Open", "High", "Low", "Close"]:
        if col in numeric_series_map:
            neg_count = int((numeric_series_map[col] < 0).sum())
            if neg_count > 0:
                errors.append(f"Column '{col}' contains {neg_count} negative price values.")

    if "Volume" in numeric_series_map:
        neg_vol = int((numeric_series_map["Volume"] < 0).sum())
        if neg_vol > 0:
            errors.append(f"Column 'Volume' contains {neg_vol} negative volume values.")

    # 6. OHLC Logical Consistency Checks
    # High must be the highest price of the day
    if all(col in numeric_series_map for col in ["High", "Low", "Open", "Close"]):
        high_s = numeric_series_map["High"]
        low_s = numeric_series_map["Low"]
        open_s = numeric_series_map["Open"]
        close_s = numeric_series_map["Close"]

        invalid_high_low = int((high_s < low_s).sum())
        if invalid_high_low > 0:
            errors.append(f"OHLC Violation: High < Low on {invalid_high_low} rows.")

        invalid_high_open = int((high_s < open_s).sum())
        if invalid_high_open > 0:
            errors.append(f"OHLC Violation: High < Open on {invalid_high_open} rows.")

        invalid_high_close = int((high_s < close_s).sum())
        if invalid_high_close > 0:
            errors.append(f"OHLC Violation: High < Close on {invalid_high_close} rows.")

        # Low must be the lowest price of the day
        invalid_low_open = int((low_s > open_s).sum())
        if invalid_low_open > 0:
            errors.append(f"OHLC Violation: Low > Open on {invalid_low_open} rows.")

        invalid_low_close = int((low_s > close_s).sum())
        if invalid_low_close > 0:
            errors.append(f"OHLC Violation: Low > Close on {invalid_low_close} rows.")

    # 7. Chronological Ordering Check
    if "Date" in df.columns and null_dates == 0 and not date_series.is_monotonic_increasing:
        errors.append("Dates are not sorted chronologically in ascending order.")

    is_valid = len(errors) == 0

    if not is_valid:
        logger.warning(f"Data validation identified {len(errors)} issues:\n - " + "\n - ".join(errors))
        if strict and any("Missing" in e or "empty" in e or "OHLC" in e for e in errors):
            raise DataValidationError("; ".join(errors))
    else:
        logger.info("Market data successfully passed all validation checks.")

    return is_valid, errors
