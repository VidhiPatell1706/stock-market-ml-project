"""
Database Initialization Script for Stock Market ML Analytics.
--------------------------------------------------------------
Executes DDL scripts to create required tables, indexes, and seed stocks in PostgreSQL.
Usage:
    python setup_database.py
"""

import sys
from pathlib import Path
from sqlalchemy import text
from src.config import SQL_DIR, DATABASE_URL
from src.logger import logger
from src.database import get_engine, test_connection


def initialize_database():
    """
    Connects to PostgreSQL, executes SQL DDL and seed scripts.
    """
    logger.info("Initializing PostgreSQL schema and seeds...")
    print("=" * 70)
    print("   STOCK MARKET ML ANALYTICS - POSTGRESQL DATABASE SETUP")
    print("=" * 70)
    print(f"Target Database URL: {DATABASE_URL.split('@')[-1] if '@' in DATABASE_URL else DATABASE_URL}")

    # Test connectivity first
    if not test_connection():
        print("\n[!] ERROR: Could not connect to PostgreSQL server.")
        print("Please check the following:")
        print("  1. PostgreSQL service is running on your machine.")
        print("  2. The database 'stock_market_db' exists in pgAdmin.")
        print("  3. Credentials in .env (DATABASE_URL) are correct.")
        print("\nTo create the database in pgAdmin:")
        print("  - Right-click 'Databases' -> 'Create' -> 'Database...' -> name: stock_market_db")
        sys.exit(1)

    engine = get_engine()

    scripts = [
        ("02_create_tables.sql", "Creating database tables..."),
        ("03_indexes.sql", "Creating performance indexes..."),
        ("04_seed_stocks.sql", "Seeding initial benchmark stocks...")
    ]

    for script_name, description in scripts:
        script_path = SQL_DIR / script_name
        if not script_path.exists():
            logger.error(f"SQL file not found: {script_path}")
            continue

        logger.info(f"{description} (from {script_name})")
        print(f"[*] {description}")

        with open(script_path, "r", encoding="utf-8") as f:
            sql_content = f.read()

        # Split statements by semicolon to avoid multi-command issues in standard drivers
        statements = [stmt.strip() for stmt in sql_content.split(";") if stmt.strip()]

        with engine.begin() as conn:
            for statement in statements:
                # Skip comments or empty blocks
                if statement.startswith("--") and "\n" not in statement:
                    continue
                conn.execute(text(statement))

    print("\n[+] Database initialization completed successfully!")
    print("Tables verified:")
    tables = ["stocks", "stock_prices", "stock_features", "model_results", "predictions", "backtest_results"]
    with engine.connect() as conn:
        for tbl in tables:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {tbl};")).fetchone()[0]
            print(f"  - {tbl:20s}: {count} rows")
    print("=" * 70)


if __name__ == "__main__":
    initialize_database()
