"""
Data Collection Module for Stock Market ML Project.
---------------------------------------------------
Fetches historical daily market data (OHLCV) using the yfinance API.
Handles ticker normalization, multi-index stripping, and local raw caching.
"""

from typing import Optional
from pathlib import Path
import pandas as pd
import yfinance as yf

from src.config import DEFAULT_TICKER, START_DATE, END_DATE, RAW_DATA_DIR
from src.logger import logger


def fetch_stock_data(
    ticker: str = DEFAULT_TICKER,
    start_date: Optional[str] = START_DATE,
    end_date: Optional[str] = END_DATE,
    save_raw: bool = True
) -> pd.DataFrame:
    """
    Downloads historical OHLCV market data for a given ticker from Yahoo Finance.

    Parameters:
    -----------
    ticker : str
        Stock ticker symbol (e.g. 'RELIANCE.NS').
    start_date : str, optional
        Start date in 'YYYY-MM-DD' format (default: '2015-01-01').
    end_date : str, optional
        End date in 'YYYY-MM-DD' format (default: None, up to current date).
    save_raw : bool
        If True, persists raw downloaded CSV in data/raw/.

    Returns:
    --------
    pd.DataFrame
        Raw market data containing columns: ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']

    Raises:
    -------
    ValueError
        If no data is returned for the given ticker and date range.
    """
    logger.info(f"Initiating market data download for '{ticker}' from {start_date} to {end_date or 'Present'}...")

    try:
        # Download data without auto-adjusting to keep true open/high/low/close prices
        df = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False
        )
    except Exception as e:
        logger.error(f"Network or API exception while downloading ticker '{ticker}': {e}")
        raise RuntimeError(f"Failed to fetch market data for {ticker}: {e}")

    if df is None or df.empty:
        err_msg = f"No historical market data returned for ticker '{ticker}' between {start_date} and {end_date}."
        logger.error(err_msg)
        raise ValueError(err_msg)

    # In newer yfinance versions, columns may be MultiIndex (e.g., ('Close', 'RELIANCE.NS'))
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Reset index so 'Date' becomes a standard column
    df = df.reset_index()

    # Identify and standardize Date column
    date_col_candidates = [c for c in df.columns if str(c).lower() in ["date", "datetime", "index"]]
    if date_col_candidates:
        df = df.rename(columns={date_col_candidates[0]: "Date"})
    else:
        df = df.rename(columns={df.columns[0]: "Date"})

    # Ensure required OHLCV columns exist
    expected_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    available_cols = [c for c in expected_cols if c in df.columns]
    
    if len(available_cols) < len(expected_cols):
        missing = set(expected_cols) - set(df.columns)
        err_msg = f"Downloaded data for '{ticker}' missing expected columns: {missing}"
        logger.error(err_msg)
        raise ValueError(err_msg)

    df = df[expected_cols].copy()

    # Optionally persist raw copy
    if save_raw:
        sanitized_ticker = ticker.replace(".", "_")
        raw_filepath = RAW_DATA_DIR / f"{sanitized_ticker}_raw.csv"
        df.to_csv(raw_filepath, index=False)
        logger.info(f"Raw market dataset saved locally to: {raw_filepath} ({len(df)} records)")

    logger.info(f"Successfully collected {len(df)} daily price bars for '{ticker}'.")
    return df


if __name__ == "__main__":
    data = fetch_stock_data()
    print("Downloaded Data Sample:")
    print(data.head())
    print("\nData Info:")
    print(data.info())
