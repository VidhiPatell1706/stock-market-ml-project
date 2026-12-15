"""
Unit tests for technical feature engineering and target generation.
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import calculate_features, calculate_rsi, prepare_ml_dataset


@pytest.fixture
def clean_sample_data():
    """Generates 70 days of mock clean stock price data."""
    dates = pd.date_range("2024-01-01", periods=70, freq="B")
    np.random.seed(42)
    # Generate geometric random walk prices
    returns = np.random.normal(0.001, 0.015, size=70)
    prices = 100.0 * np.cumprod(1 + returns)
    volumes = np.random.randint(10000, 50000, size=70)

    return pd.DataFrame({
        "trade_date": dates,
        "open_price": prices * 0.99,
        "high_price": prices * 1.01,
        "low_price": prices * 0.98,
        "close_price": prices,
        "volume": volumes
    })


def test_daily_return_calculation(clean_sample_data):
    """Verifies that daily return formula is accurate."""
    features = calculate_features(clean_sample_data)
    expected_ret = (clean_sample_data["close_price"].iloc[1] - clean_sample_data["close_price"].iloc[0]) / clean_sample_data["close_price"].iloc[0]
    actual_ret = features["daily_return"].iloc[1]
    assert np.isclose(expected_ret, actual_ret, atol=1e-6)


def test_sma_calculation(clean_sample_data):
    """Verifies that SMA 10 matches the rolling 10-day mean."""
    features = calculate_features(clean_sample_data)
    expected_sma10 = clean_sample_data["close_price"].iloc[:10].mean()
    actual_sma10 = features["sma_10"].iloc[9]
    assert np.isclose(expected_sma10, actual_sma10, atol=1e-5)


def test_rsi_bounds(clean_sample_data):
    """Verifies that RSI values are strictly bounded between 0 and 100 and preserve warm-up NaNs."""
    rsi_series = calculate_rsi(clean_sample_data["close_price"], period=14)
    assert rsi_series.iloc[:13].isna().all()
    valid_rsi = rsi_series.dropna()
    assert len(valid_rsi) > 0
    assert (valid_rsi >= 0.0).all()
    assert (valid_rsi <= 100.0).all()


def test_target_generation_and_leakage(clean_sample_data):
    """Verifies that target is 1 when next close > today's close and last row is NaN."""
    features = calculate_features(clean_sample_data)
    
    # Check intermediate row target logic
    c0 = features["close_price"].iloc[10]
    c1 = features["close_price"].iloc[11]
    expected_target = 1.0 if c1 > c0 else 0.0
    actual_target = features["target"].iloc[10]
    assert actual_target == expected_target

    # Crucial check: Last row target must be NaN (future close unknown)
    assert pd.isna(features["target"].iloc[-1])


def test_prepare_ml_dataset_drops_nans(clean_sample_data):
    """Verifies that prepare_ml_dataset produces zero missing values."""
    features = calculate_features(clean_sample_data)
    ml_df = prepare_ml_dataset(features)
    assert not ml_df.isna().any().any()
    assert len(ml_df) < len(clean_sample_data)  # Dropped initial rolling window and last target
    assert set(ml_df["target"].unique()).issubset({0, 1})
