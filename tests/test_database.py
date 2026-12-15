"""
Unit tests for database module schema creation and query utilities.
Uses SQLite in-memory engine for offline unit test execution.
"""

import pytest
import pandas as pd
from sqlalchemy import create_engine, text
from src.database import test_connection as db_test_connection


def test_test_connection_returns_bool():
    """Verifies that test_connection returns a boolean without unhandled crashes."""
    res = db_test_connection()
    assert isinstance(res, bool)


def test_sqlite_in_memory_schema_compatibility():
    """Verifies that table schemas and queries execute cleanly on standard SQL engines."""
    engine = create_engine("sqlite:///:memory:")
    
    # Create test stocks table
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE stocks (
                stock_id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT UNIQUE NOT NULL,
                company_name TEXT NOT NULL,
                exchange TEXT NOT NULL,
                sector TEXT
            );
        """))
        conn.execute(text("""
            INSERT INTO stocks (symbol, company_name, exchange, sector)
            VALUES ('RELIANCE.NS', 'Reliance Industries Ltd', 'NSE', 'Energy');
        """))
        
        row = conn.execute(text("SELECT symbol, company_name FROM stocks WHERE symbol = 'RELIANCE.NS'")).fetchone()
        assert row[0] == "RELIANCE.NS"
        assert row[1] == "Reliance Industries Ltd"
