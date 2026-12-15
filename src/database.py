"""
Database access and persistence layer for the Stock Market ML Project.
----------------------------------------------------------------------
Provides a robust, parameterized SQLAlchemy interface to PostgreSQL.
Handles connection management, idempotent schema initialization, 
ON CONFLICT upsert operations, and analytical query execution.
"""

from datetime import datetime, date
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text, Engine
from sqlalchemy.exc import SQLAlchemyError

from src.config import DATABASE_URL, DEFAULT_TICKER, DEFAULT_COMPANY_NAME, DEFAULT_EXCHANGE, DEFAULT_SECTOR
from src.logger import logger

# Singleton engine cache
_ENGINE: Optional[Engine] = None


def get_engine() -> Engine:
    """
    Returns a singleton SQLAlchemy engine instance configured with connection pooling.
    """
    global _ENGINE
    if _ENGINE is None:
        try:
            _ENGINE = create_engine(
                DATABASE_URL,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10
            )
        except Exception as e:
            logger.error(f"Failed to create SQLAlchemy engine with URL '{DATABASE_URL}': {e}")
            raise
    return _ENGINE


def test_connection() -> bool:
    """
    Tests connectivity to the PostgreSQL server.

    Returns:
    --------
    bool
        True if connection succeeded, False otherwise.
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            version_str = result.fetchone()[0]
            logger.info(f"PostgreSQL connection verified successfully. Version: {version_str}")
            return True
    except SQLAlchemyError as e:
        logger.warning(f"PostgreSQL connection test failed: {e}")
        return False


def get_or_create_stock(
    symbol: str = DEFAULT_TICKER,
    company_name: str = DEFAULT_COMPANY_NAME,
    exchange: str = DEFAULT_EXCHANGE,
    sector: str = DEFAULT_SECTOR
) -> int:
    """
    Retrieves the stock_id for a symbol, creating the stock record if it does not exist.

    Parameters:
    -----------
    symbol : str
        The ticker symbol (e.g., 'RELIANCE.NS').
    company_name : str
        Full legal company name.
    exchange : str
        Listing exchange (default: 'NSE').
    sector : str
        Industry sector classification.

    Returns:
    --------
    int
        The primary key stock_id.
    """
    engine = get_engine()
    with engine.begin() as conn:
        # Check if already exists
        query_find = text("SELECT stock_id FROM stocks WHERE symbol = :symbol")
        row = conn.execute(query_find, {"symbol": symbol}).fetchone()
        if row:
            return int(row[0])

        # Insert new stock
        query_insert = text("""
            INSERT INTO stocks (symbol, company_name, exchange, sector)
            VALUES (:symbol, :company_name, :exchange, :sector)
            ON CONFLICT (symbol) DO UPDATE 
            SET company_name = EXCLUDED.company_name
            RETURNING stock_id;
        """)
        new_row = conn.execute(
            query_insert,
            {
                "symbol": symbol,
                "company_name": company_name,
                "exchange": exchange,
                "sector": sector
            }
        ).fetchone()
        stock_id = int(new_row[0])
        logger.info(f"Registered stock symbol '{symbol}' with stock_id={stock_id}")
        return stock_id


def insert_stock_prices(stock_id: int, df: pd.DataFrame) -> int:
    """
    Inserts or updates daily price bars using PostgreSQL ON CONFLICT upsert.

    Parameters:
    -----------
    stock_id : int
        Foreign key reference to stocks table.
    df : pd.DataFrame
        DataFrame with columns: ['trade_date', 'open_price', 'high_price', 'low_price', 'close_price', 'volume']

    Returns:
    --------
    int
        Number of price records inserted/updated.
    """
    if df.empty:
        logger.warning("Empty DataFrame passed to insert_stock_prices; skipping insertion.")
        return 0

    engine = get_engine()
    records_count = 0

    upsert_sql = text("""
        INSERT INTO stock_prices (
            stock_id, trade_date, open_price, high_price, low_price, close_price, volume
        ) VALUES (
            :stock_id, :trade_date, :open_price, :high_price, :low_price, :close_price, :volume
        )
        ON CONFLICT (stock_id, trade_date) DO UPDATE SET
            open_price = EXCLUDED.open_price,
            high_price = EXCLUDED.high_price,
            low_price = EXCLUDED.low_price,
            close_price = EXCLUDED.close_price,
            volume = EXCLUDED.volume;
    """)

    # Normalize column names in payload
    payload = []
    for _, row in df.iterrows():
        # Handle string or Timestamp trade_date
        t_date = row['trade_date']
        if isinstance(t_date, (pd.Timestamp, datetime, date)):
            t_date = t_date.strftime("%Y-%m-%d")

        payload.append({
            "stock_id": stock_id,
            "trade_date": t_date,
            "open_price": float(row["open_price"]),
            "high_price": float(row["high_price"]),
            "low_price": float(row["low_price"]),
            "close_price": float(row["close_price"]),
            "volume": int(row["volume"])
        })

    with engine.begin() as conn:
        conn.execute(upsert_sql, payload)
        records_count = len(payload)

    logger.info(f"Successfully upserted {records_count} price rows for stock_id={stock_id}.")
    return records_count


def get_stock_prices(symbol: str = DEFAULT_TICKER, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Retrieves clean historical price series from PostgreSQL for a given symbol.

    Parameters:
    -----------
    symbol : str
        Stock ticker symbol.
    start_date : str, optional
        Filter start date (YYYY-MM-DD).
    end_date : str, optional
        Filter end date (YYYY-MM-DD).

    Returns:
    --------
    pd.DataFrame
        DataFrame sorted chronologically by trade_date.
    """
    engine = get_engine()
    query_parts = [
        "SELECT p.trade_date, p.open_price, p.high_price, p.low_price, p.close_price, p.volume",
        "FROM stock_prices p",
        "JOIN stocks s ON p.stock_id = s.stock_id",
        "WHERE s.symbol = :symbol"
    ]
    params: Dict[str, Any] = {"symbol": symbol}

    if start_date:
        query_parts.append("AND p.trade_date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        query_parts.append("AND p.trade_date <= :end_date")
        params["end_date"] = end_date

    query_parts.append("ORDER BY p.trade_date ASC;")
    sql = text(" ".join(query_parts))

    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params=params)

    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        # Cast numeric types
        for col in ["open_price", "high_price", "low_price", "close_price"]:
            df[col] = df[col].astype(float)
        df["volume"] = df["volume"].astype(int)

    logger.info(f"Retrieved {len(df)} price rows for '{symbol}' from PostgreSQL.")
    return df


def insert_features(stock_id: int, df: pd.DataFrame) -> int:
    """
    Inserts or updates computed technical indicator features in stock_features table.

    Parameters:
    -----------
    stock_id : int
        Stock foreign key.
    df : pd.DataFrame
        DataFrame containing computed indicators and optional target.

    Returns:
    --------
    int
        Number of feature rows stored.
    """
    if df.empty:
        return 0

    engine = get_engine()
    upsert_sql = text("""
        INSERT INTO stock_features (
            stock_id, trade_date, daily_return, sma_10, sma_20, sma_50,
            ema_10, ema_20, volatility, rsi, volume_change, target
        ) VALUES (
            :stock_id, :trade_date, :daily_return, :sma_10, :sma_20, :sma_50,
            :ema_10, :ema_20, :volatility, :rsi, :volume_change, :target
        )
        ON CONFLICT (stock_id, trade_date) DO UPDATE SET
            daily_return = EXCLUDED.daily_return,
            sma_10 = EXCLUDED.sma_10,
            sma_20 = EXCLUDED.sma_20,
            sma_50 = EXCLUDED.sma_50,
            ema_10 = EXCLUDED.ema_10,
            ema_20 = EXCLUDED.ema_20,
            volatility = EXCLUDED.volatility,
            rsi = EXCLUDED.rsi,
            volume_change = EXCLUDED.volume_change,
            target = EXCLUDED.target;
    """)

    def _safe_float(val):
        if val is None or pd.isna(val) or (isinstance(val, (int, float, np.number)) and np.isinf(val)):
            return None
        return float(val)

    payload = []
    for _, row in df.iterrows():
        t_date = row['trade_date']
        if isinstance(t_date, (pd.Timestamp, datetime, date)):
            t_date = t_date.strftime("%Y-%m-%d")

        # Safely extract floats or None for NaNs
        target_val = row.get("target")
        if pd.isna(target_val) or target_val is None or np.isinf(target_val):
            target_int = None
        else:
            target_int = int(target_val)

        payload.append({
            "stock_id": stock_id,
            "trade_date": t_date,
            "daily_return": _safe_float(row.get("daily_return")),
            "sma_10": _safe_float(row.get("sma_10")),
            "sma_20": _safe_float(row.get("sma_20")),
            "sma_50": _safe_float(row.get("sma_50")),
            "ema_10": _safe_float(row.get("ema_10")),
            "ema_20": _safe_float(row.get("ema_20")),
            "volatility": _safe_float(row.get("volatility")),
            "rsi": _safe_float(row.get("rsi")),
            "volume_change": _safe_float(row.get("volume_change")),
            "target": target_int
        })

    with engine.begin() as conn:
        conn.execute(upsert_sql, payload)

    logger.info(f"Successfully upserted {len(payload)} feature rows for stock_id={stock_id}.")
    return len(payload)


def get_features(symbol: str = DEFAULT_TICKER, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Retrieves historical engineered features for a stock.
    """
    engine = get_engine()
    query_parts = [
        "SELECT f.trade_date, f.daily_return, f.sma_10, f.sma_20, f.sma_50,",
        "       f.ema_10, f.ema_20, f.volatility, f.rsi, f.volume_change, f.target",
        "FROM stock_features f",
        "JOIN stocks s ON f.stock_id = s.stock_id",
        "WHERE s.symbol = :symbol"
    ]
    params: Dict[str, Any] = {"symbol": symbol}

    if start_date:
        query_parts.append("AND f.trade_date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        query_parts.append("AND f.trade_date <= :end_date")
        params["end_date"] = end_date

    query_parts.append("ORDER BY f.trade_date ASC;")
    sql = text(" ".join(query_parts))

    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params=params)

    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    return df


def insert_model_result(
    stock_id: int,
    model_name: str,
    accuracy: float,
    precision: float,
    recall: float,
    f1: float,
    roc_auc: Optional[float],
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str
) -> int:
    """
    Logs out-of-sample evaluation metrics into the model_results table.
    """
    engine = get_engine()
    insert_sql = text("""
        INSERT INTO model_results (
            stock_id, model_name, accuracy, precision_score, recall_score,
            f1_score, roc_auc, training_start_date, training_end_date,
            test_start_date, test_end_date
        ) VALUES (
            :stock_id, :model_name, :accuracy, :precision, :recall,
            :f1, :roc_auc, :train_start, :train_end, :test_start, :test_end
        )
        RETURNING result_id;
    """)

    with engine.begin() as conn:
        row = conn.execute(
            insert_sql,
            {
                "stock_id": stock_id,
                "model_name": model_name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
                "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end
            }
        ).fetchone()
        result_id = int(row[0])

    logger.info(f"Stored evaluation result for '{model_name}' (ID={result_id}, Accuracy={accuracy:.4f}, F1={f1:.4f})")
    return result_id


def get_model_results(symbol: str = DEFAULT_TICKER) -> pd.DataFrame:
    """
    Retrieves logged model evaluation metrics for a given stock.
    """
    engine = get_engine()
    sql = text("""
        SELECT m.model_name, m.accuracy, m.precision_score, m.recall_score,
               m.f1_score, m.roc_auc, m.test_start_date, m.test_end_date,
               m.training_timestamp
        FROM model_results m
        JOIN stocks s ON m.stock_id = s.stock_id
        WHERE s.symbol = :symbol
        ORDER BY m.f1_score DESC, m.training_timestamp DESC;
    """)
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params={"symbol": symbol})
    return df


def insert_prediction(
    stock_id: int,
    prediction_date: str,
    predicted_direction: str,
    probability_up: float,
    model_name: str
) -> int:
    """
    Inserts a forward-looking direction prediction.
    """
    engine = get_engine()
    insert_sql = text("""
        INSERT INTO predictions (
            stock_id, prediction_date, predicted_direction, probability_up, model_name
        ) VALUES (
            :stock_id, :prediction_date, :predicted_direction, :probability_up, :model_name
        )
        RETURNING prediction_id;
    """)

    with engine.begin() as conn:
        row = conn.execute(
            insert_sql,
            {
                "stock_id": stock_id,
                "prediction_date": prediction_date,
                "predicted_direction": predicted_direction,
                "probability_up": round(float(probability_up), 4),
                "model_name": model_name
            }
        ).fetchone()
        prediction_id = int(row[0])

    logger.info(f"Recorded prediction: Date={prediction_date}, Dir={predicted_direction}, Prob={probability_up:.2%}")
    return prediction_id


def get_predictions(symbol: str = DEFAULT_TICKER, limit: int = 15) -> pd.DataFrame:
    """
    Retrieves the most recent predictions for a stock.
    """
    engine = get_engine()
    sql = text("""
        SELECT p.prediction_id, p.prediction_date, p.predicted_direction,
               p.probability_up, p.model_name, p.created_at
        FROM predictions p
        JOIN stocks s ON p.stock_id = s.stock_id
        WHERE s.symbol = :symbol
        ORDER BY p.prediction_date DESC, p.created_at DESC
        LIMIT :limit;
    """)
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params={"symbol": symbol, "limit": limit})
    return df


def insert_backtest_result(
    stock_id: int,
    model_name: str,
    strategy_return: float,
    buy_hold_return: float,
    max_drawdown: float,
    sharpe_ratio: Optional[float],
    start_date: str,
    end_date: str
) -> int:
    """
    Inserts historical strategy simulation backtest results.
    """
    engine = get_engine()
    insert_sql = text("""
        INSERT INTO backtest_results (
            stock_id, model_name, strategy_return, buy_hold_return,
            max_drawdown, sharpe_ratio, start_date, end_date
        ) VALUES (
            :stock_id, :model_name, :strategy_return, :buy_hold_return,
            :max_drawdown, :sharpe_ratio, :start_date, :end_date
        )
        RETURNING backtest_id;
    """)

    with engine.begin() as conn:
        row = conn.execute(
            insert_sql,
            {
                "stock_id": stock_id,
                "model_name": model_name,
                "strategy_return": round(float(strategy_return), 4),
                "buy_hold_return": round(float(buy_hold_return), 4),
                "max_drawdown": round(float(max_drawdown), 4),
                "sharpe_ratio": round(float(sharpe_ratio), 4) if sharpe_ratio is not None else None,
                "start_date": start_date,
                "end_date": end_date
            }
        ).fetchone()
        backtest_id = int(row[0])

    logger.info(f"Recorded backtest result: Strategy Return={strategy_return:.2%}, Buy&Hold={buy_hold_return:.2%}")
    return backtest_id


def get_backtest_results(symbol: str = DEFAULT_TICKER) -> pd.DataFrame:
    """
    Retrieves logged backtest results for a stock.
    """
    engine = get_engine()
    sql = text("""
        SELECT b.model_name, b.strategy_return, b.buy_hold_return,
               b.max_drawdown, b.sharpe_ratio, b.start_date, b.end_date,
               b.created_at
        FROM backtest_results b
        JOIN stocks s ON b.stock_id = s.stock_id
        WHERE s.symbol = :symbol
        ORDER BY b.created_at DESC;
    """)
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params={"symbol": symbol})
    return df


def get_database_summary() -> Dict[str, int]:
    """
    Retrieves total record counts across all primary tables.
    """
    engine = get_engine()
    counts = {}
    tables = ["stocks", "stock_prices", "stock_features", "model_results", "predictions", "backtest_results"]
    with engine.connect() as conn:
        for t in tables:
            try:
                res = conn.execute(text(f"SELECT COUNT(*) FROM {t};"))
                counts[t] = int(res.fetchone()[0])
            except Exception:
                counts[t] = 0
    return counts
