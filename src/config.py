"""
Configuration module for the Stock Market ML Analytics Project.
---------------------------------------------------------------
Centralizes all project configurations, file paths, database parameters,
technical indicator window sizes, and machine learning hyperparameters.
Uses environment variables with safe defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# =====================================================================
# DIRECTORY PATHS (Cross-platform using pathlib)
# =====================================================================
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
SQL_DIR = BASE_DIR / "sql"
LOGS_DIR = BASE_DIR

# Ensure necessary output directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Saved Model Path
MODEL_PATH = MODELS_DIR / "final_model.pkl"
MODEL_METRICS_PATH = REPORTS_DIR / "model_results.csv"

# =====================================================================
# DATABASE CONFIGURATION
# =====================================================================
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/stock_market_db"
)

# =====================================================================
# DEFAULT MARKET DATA CONFIGURATION
# =====================================================================
DEFAULT_TICKER = os.getenv("TICKER", "RELIANCE.NS")
DEFAULT_COMPANY_NAME = os.getenv("COMPANY_NAME", "Reliance Industries Ltd")
DEFAULT_EXCHANGE = os.getenv("EXCHANGE", "NSE")
DEFAULT_SECTOR = "Energy / Conglomerate"
START_DATE = os.getenv("START_DATE", "2015-01-01")
END_DATE = os.getenv("END_DATE", None)  # None fetches up to the latest available day

# Supported tickers for user selection in Streamlit / CLI
SUPPORTED_TICKERS = {
    "RELIANCE.NS": {
        "company_name": "Reliance Industries Ltd",
        "exchange": "NSE",
        "sector": "Energy & Retail"
    },
    "TCS.NS": {
        "company_name": "Tata Consultancy Services Ltd",
        "exchange": "NSE",
        "sector": "Information Technology"
    },
    "INFY.NS": {
        "company_name": "Infosys Ltd",
        "exchange": "NSE",
        "sector": "Information Technology"
    },
    "HDFCBANK.NS": {
        "company_name": "HDFC Bank Ltd",
        "exchange": "NSE",
        "sector": "Banking & Financials"
    },
    "ICICIBANK.NS": {
        "company_name": "ICICI Bank Ltd",
        "exchange": "NSE",
        "sector": "Banking & Financials"
    },
    "ITC.NS": {
        "company_name": "ITC Ltd",
        "exchange": "NSE",
        "sector": "Consumer Goods"
    }
}

# =====================================================================
# FEATURE ENGINEERING WINDOWS
# =====================================================================
SMA_WINDOWS = [10, 20, 50]
EMA_WINDOWS = [10, 20]
VOLATILITY_WINDOW = 20
RSI_WINDOW = 14

# List of engineered feature column names used for ML models
FEATURE_COLUMNS = [
    "daily_return",
    "sma_10",
    "sma_20",
    "sma_50",
    "ema_10",
    "ema_20",
    "volatility",
    "rsi",
    "volume_change"
]

TARGET_COLUMN = "target"

# =====================================================================
# MACHINE LEARNING CONFIGURATION
# =====================================================================
# Chronological Train/Test Split Date
# Data strictly before this date is used for Training/Validation
# Data on or after this date is held out as the Unseen Test set
TEST_START_DATE = os.getenv("TEST_START_DATE", "2025-01-01")

# TimeSeriesSplit folds for hyperparameter tuning
CV_SPLITS = 5
RANDOM_STATE = 42

# Hyperparameter search grids for tuning
PARAM_GRIDS = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__penalty": ["l2"],
        "classifier__solver": ["lbfgs"]
    },
    "Random Forest": {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 5, 8, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },
    "Support Vector Machine": {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": ["scale", "auto", 0.01],
        "classifier__kernel": ["rbf"]
    }
}

# =====================================================================
# BACKTESTING CONFIGURATION
# =====================================================================
# Transaction cost per trade (slippage + brokerage + exchange fees)
# e.g., 0.001 = 0.10% per transaction
TRANSACTION_COST = float(os.getenv("TRANSACTION_COST", "0.001"))
ANNUAL_TRADING_DAYS = 252  # Standard Indian market trading days per year
RISK_FREE_RATE = 0.06      # 6% Indian risk-free rate approximation for Sharpe calculation
