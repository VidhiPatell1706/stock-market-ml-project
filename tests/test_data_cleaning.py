"""
Unit tests for data cleaning and normalization module.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_cleaning import clean_stock_data


def test_clean_stock_data_standardizes_columns():
    """Verifies that column names are converted to snake_case format."""
    df_raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02"],
        "Open": [100.0, 101.0],
        "High": [105.0, 106.0],
        "Low": [98.0, 99.0],
        "Close": [102.0, 103.0],
        "Volume": [1000, 2000]
    })
    cleaned = clean_stock_data(df_raw, save_processed=False)
    expected_cols = ["trade_date", "open_price", "high_price", "low_price", "close_price", "volume"]
    assert list(cleaned.columns) == expected_cols


def test_clean_stock_data_removes_duplicates():
    """Verifies duplicate date entries are collapsed."""
    df_raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "Open": [100.0, 100.5, 101.0],
        "High": [105.0, 105.5, 106.0],
        "Low": [98.0, 98.5, 99.0],
        "Close": [102.0, 102.5, 103.0],
        "Volume": [1000, 1500, 2000]
    })
    cleaned = clean_stock_data(df_raw, save_processed=False)
    assert len(cleaned) == 2
    # Ensure last duplicate record was retained
    assert cleaned.iloc[0]["close_price"] == 102.5


def test_clean_stock_data_drops_invalid_rows():
    """Verifies that non-positive price records are dropped."""
    df_raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "Open": [100.0, -50.0, 102.0],  # Invalid second row
        "High": [105.0, 60.0, 107.0],
        "Low": [98.0, 40.0, 99.0],
        "Close": [102.0, 55.0, 104.0],
        "Volume": [1000, 2000, 3000]
    })
    cleaned = clean_stock_data(df_raw, save_processed=False)
    assert len(cleaned) == 2
    assert (cleaned["open_price"] > 0).all()


def test_clean_stock_data_drops_ohlc_violations():
    """Verifies rows violating High >= Close or Low <= Open are removed."""
    df_raw = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-02"],
        "Open": [100.0, 100.0],
        "High": [105.0, 101.0],
        "Low": [98.0, 99.0],
        "Close": [102.0, 104.0],  # High (101) < Close (104) on row 2
        "Volume": [1000, 2000]
    })
    cleaned = clean_stock_data(df_raw, save_processed=False)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["close_price"] == 102.0
