"""
Historical Backtesting Module for Stock Market ML Project.
----------------------------------------------------------
Simulates an out-of-sample trading strategy against a passive Buy-and-Hold benchmark:
- Rule: Long position when model predicts UP (1); Flat/Cash position when model predicts DOWN (0).
- Incorporates configurable transaction costs for position switches.
- Computes Cumulative Returns, Maximum Drawdown, and Annualized Sharpe Ratio.
- No future-leakage: Signals rely solely on information known at the close of trading day t.
"""

from typing import Dict, Any, Tuple, Optional
from datetime import datetime, date
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_TICKER, FEATURE_COLUMNS, TRANSACTION_COST,
    ANNUAL_TRADING_DAYS, RISK_FREE_RATE
)
from src.logger import logger
from src.database import get_or_create_stock, insert_backtest_result, test_connection


def run_backtest(
    test_df: pd.DataFrame,
    model: Any,
    model_name: str = "Trained Model",
    ticker: str = DEFAULT_TICKER,
    transaction_cost: float = TRANSACTION_COST,
    save_to_db: bool = True
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Executes a historical strategy backtest on the out-of-sample test period.

    Parameters:
    -----------
    test_df : pd.DataFrame
        Test set containing ['trade_date', 'close_price', 'daily_return', FEATURE_COLUMNS].
    model : Any
        Trained classification pipeline.
    model_name : str
        Algorithm name.
    ticker : str
        Stock symbol.
    transaction_cost : float
        Proportional cost deducted on each position transition (e.g., 0.001 = 0.10%).
    save_to_db : bool
        Whether to store summary metrics in PostgreSQL.

    Returns:
    --------
    Tuple[Dict[str, Any], pd.DataFrame]
        (Summary metrics dictionary, Daily backtest simulation time series)
    """
    logger.info(f"Running historical strategy backtest for {ticker} ({len(test_df)} test bars)...")

    df = test_df.copy().sort_values(by="trade_date", ascending=True).reset_index(drop=True)
    if df.empty:
        raise ValueError("Cannot run backtest on an empty test DataFrame.")

    # 1. Generate model signals (1 = Long, 0 = Cash)
    X_test = df[FEATURE_COLUMNS]
    df["predicted_signal"] = model.predict(X_test)

    # 2. Position Alignment:
    # A prediction made at day t's close governs the return earned on day t+1.
    # Therefore, position on day t+1 is the signal generated on day t.
    df["position"] = df["predicted_signal"].shift(1).fillna(0)

    # 3. Benchmark Daily Return (Market Buy & Hold)
    # If daily_return is not already present, calculate from close_price
    if "daily_return" not in df.columns:
        df["daily_return"] = df["close_price"].pct_change().fillna(0.0)

    # 4. Model Strategy Gross Return
    df["strategy_gross_return"] = df["position"] * df["daily_return"]

    # 5. Transaction Costs (Deducted when position changes: 0 -> 1 or 1 -> 0)
    df["position_change"] = df["position"].diff().abs().fillna(0)
    df["cost"] = df["position_change"] * transaction_cost
    df["strategy_net_return"] = df["strategy_gross_return"] - df["cost"]

    # 6. Cumulative Returns (Compounded Wealth Index starting at 1.0)
    df["cumulative_benchmark"] = (1.0 + df["daily_return"]).cumprod()
    df["cumulative_strategy"] = (1.0 + df["strategy_net_return"]).cumprod()

    # Normalize baseline to 1.0
    if len(df) > 0:
        df["cumulative_benchmark"] = df["cumulative_benchmark"] / df["cumulative_benchmark"].iloc[0]
        df["cumulative_strategy"] = df["cumulative_strategy"] / df["cumulative_strategy"].iloc[0]

    # 7. Maximum Drawdown Calculation
    # Peak cumulative wealth reached so far
    df["strategy_peak"] = df["cumulative_strategy"].cummax()
    df["strategy_drawdown"] = (df["cumulative_strategy"] - df["strategy_peak"]) / df["strategy_peak"]
    max_drawdown = float(df["strategy_drawdown"].min())  # Will be <= 0.0

    # Benchmark Drawdown
    df["benchmark_peak"] = df["cumulative_benchmark"].cummax()
    df["benchmark_drawdown"] = (df["cumulative_benchmark"] - df["benchmark_peak"]) / df["benchmark_peak"]
    bench_max_drawdown = float(df["benchmark_drawdown"].min())

    # 8. Cumulative & Annualized Metrics
    total_strategy_return = float(df["cumulative_strategy"].iloc[-1] - 1.0) if len(df) > 0 else 0.0
    total_benchmark_return = float(df["cumulative_benchmark"].iloc[-1] - 1.0) if len(df) > 0 else 0.0

    # Sharpe Ratio: (Mean Return - Daily Risk Free) / Std(Daily Return) * sqrt(252)
    daily_rf = RISK_FREE_RATE / ANNUAL_TRADING_DAYS
    excess_returns = df["strategy_net_return"] - daily_rf
    return_std = float(df["strategy_net_return"].std())

    if return_std > 1e-8:
        sharpe_ratio = float((excess_returns.mean() / return_std) * np.sqrt(ANNUAL_TRADING_DAYS))
    else:
        sharpe_ratio = 0.0

    # Number of trades executed
    total_trades = int(df["position_change"].sum())
    win_trades = int(((df["position"] == 1) & (df["daily_return"] > 0)).sum())
    total_active_days = int((df["position"] == 1).sum())
    win_rate = (win_trades / total_active_days) if total_active_days > 0 else 0.0

    start_date_str = df["trade_date"].iloc[0].strftime("%Y-%m-%d") if isinstance(df["trade_date"].iloc[0], (pd.Timestamp, datetime, date)) else str(df["trade_date"].iloc[0])
    end_date_str = df["trade_date"].iloc[-1].strftime("%Y-%m-%d") if isinstance(df["trade_date"].iloc[-1], (pd.Timestamp, datetime, date)) else str(df["trade_date"].iloc[-1])

    summary = {
        "ticker": ticker,
        "model_name": model_name,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "total_test_days": len(df),
        "total_trades": total_trades,
        "active_long_days": total_active_days,
        "win_rate_pct": float(win_rate * 100.0),
        "strategy_return": float(total_strategy_return),
        "buy_hold_return": float(total_benchmark_return),
        "max_drawdown": float(max_drawdown),
        "benchmark_max_drawdown": float(bench_max_drawdown),
        "sharpe_ratio": float(sharpe_ratio),
        "transaction_cost_applied": float(transaction_cost)
    }

    logger.info(
        f"Backtest Completed [{model_name}]: Strategy Return = {total_strategy_return:.2%}, "
        f"Buy&Hold = {total_benchmark_return:.2%}, Max Drawdown = {max_drawdown:.2%}, Sharpe = {sharpe_ratio:.2f}"
    )

    # Persist summary to PostgreSQL
    if save_to_db:
        try:
            if test_connection():
                stock_id = get_or_create_stock(symbol=ticker)
                insert_backtest_result(
                    stock_id=stock_id,
                    model_name=model_name,
                    strategy_return=total_strategy_return,
                    buy_hold_return=total_benchmark_return,
                    max_drawdown=max_drawdown,
                    sharpe_ratio=sharpe_ratio,
                    start_date=start_date_str,
                    end_date=end_date_str
                )
        except Exception as e:
            logger.warning(f"Could not persist backtest results to database: {e}")

    return summary, df
