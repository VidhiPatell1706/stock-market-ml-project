"""
Unit tests for data validation module.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_validation import validate_raw_data, DataValidationError


@pytest.fixture
def valid_market_data():
    """Provides a pristine 10-row market DataFrame."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    return pd.DataFrame({
        "Date": dates,
        "Open": [100.0, 102.0, 101.5, 104.0, 103.5, 105.0, 107.0, 106.0, 108.0, 110.0],
        "High": [103.0, 104.0, 103.0, 106.0, 105.5, 108.0, 109.0, 107.5, 111.0, 112.0],
        "Low": [99.0, 101.0, 100.0, 102.5, 102.0, 104.0, 105.5, 104.0, 107.0, 109.0],
        "Close": [102.0, 101.5, 102.8, 103.5, 105.0, 107.0, 106.0, 107.5, 110.0, 111.5],
        "Volume": [10000, 12000, 11500, 13000, 12500, 14000, 13500, 15000, 16000, 17000]
    })


def test_valid_data_passes(valid_market_data):
    """Verifies that logically consistent market data passes validation."""
    is_valid, errors = validate_raw_data(valid_market_data, strict=True)
    assert is_valid is True
    assert len(errors) == 0


def test_missing_column_fails(valid_market_data):
    """Verifies that missing essential columns like 'Close' raises DataValidationError."""
    corrupted = valid_market_data.drop(columns=["Close"])
    with pytest.raises(DataValidationError):
        validate_raw_data(corrupted, strict=True)


def test_negative_price_fails(valid_market_data):
    """Verifies that negative prices are flagged as invalid."""
    corrupted = valid_market_data.copy()
    corrupted.loc[2, "Low"] = -10.0
    is_valid, errors = validate_raw_data(corrupted, strict=False)
    assert is_valid is False
    assert any("negative price" in e for e in errors)


def test_negative_volume_fails(valid_market_data):
    """Verifies that negative volume is flagged as invalid."""
    corrupted = valid_market_data.copy()
    corrupted.loc[3, "Volume"] = -500
    is_valid, errors = validate_raw_data(corrupted, strict=False)
    assert is_valid is False
    assert any("negative volume" in e for e in errors)


def test_ohlc_high_less_than_low(valid_market_data):
    """Verifies that High < Low violates OHLC geometric rules."""
    corrupted = valid_market_data.copy()
    corrupted.loc[1, "High"] = 90.0  # Low is 101.0
    with pytest.raises(DataValidationError):
        validate_raw_data(corrupted, strict=True)


def test_unsorted_dates_detected(valid_market_data):
    """Verifies that non-chronological dates produce a warning/error."""
    corrupted = valid_market_data.copy()
    corrupted = corrupted.iloc[::-1].reset_index(drop=True)
    is_valid, errors = validate_raw_data(corrupted, strict=False)
    assert is_valid is False
    assert any("not sorted chronologically" in e for e in errors)


def test_missing_date_non_strict(valid_market_data):
    """Verifies missing Date column returns errors cleanly without KeyError when strict=False."""
    corrupted = valid_market_data.drop(columns=["Date"])
    is_valid, errors = validate_raw_data(corrupted, strict=False)
    assert is_valid is False
    assert any("Missing required" in e for e in errors)


def test_non_numeric_price_does_not_crash(valid_market_data):
    """Verifies string values in price columns report validation errors without TypeError."""
    corrupted = valid_market_data.copy()
    corrupted["Close"] = corrupted["Close"].astype(object)
    corrupted.loc[0, "Close"] = "bad_value"
    is_valid, errors = validate_raw_data(corrupted, strict=False)
    assert is_valid is False
    assert any("null or non-numeric" in e for e in errors)
