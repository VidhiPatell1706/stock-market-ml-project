# Stock Market Analytics and Machine Learning Direction Prediction System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%2B-336791.svg)](https://www.postgresql.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An end-to-end, production-grade Data Science and Machine Learning application that collects historical National Stock Exchange (NSE) India market data, enforces financial data integrity, stores structured records in PostgreSQL, engineers technical indicators, trains time-series-safe classification pipelines to predict next-trading-day price direction (1=UP, 0=DOWN), evaluates models without data leakage, executes out-of-sample backtesting against passive benchmarks, and serves an interactive Streamlit dashboard.

---

## 📌 Financial & Educational Disclaimer

> **IMPORTANT NOTICE:** This project is developed strictly for **educational, academic, and analytical demonstration purposes**. It uses historical market data to showcase data engineering, machine learning pipelines, and quantitative backtesting principles. **Predictions and historical backtest simulations do NOT guarantee future market results and must NEVER be construed as financial, investment, or trading advice.**

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    A[Yahoo Finance API yfinance] -->|Raw OHLCV Bars| B[src/data_collection.py]
    B -->|Raw CSV Backup| C[(data/raw/)]
    B --> D[src/data_validation.py]
    D -->|Integrity Checks| E[src/data_cleaning.py]
    E -->|Cleaned CSV Backup| F[(data/processed/)]
    E -->|SQLAlchemy Upsert| G[(PostgreSQL: stock_market_db)]
    
    G -->|Clean Historical Prices| H[src/feature_engineering.py]
    H -->|Technical Indicators & Target| I[(PostgreSQL: stock_features)]
    
    H --> J[src/model_training.py]
    subgraph Machine Learning Pipeline
        J --> K[Chronological Split: TEST_START_DATE]
        K --> L[TimeSeriesSplit Cross-Validation]
        L --> M[Scikit-learn Pipelines: StandardScaler + Classifiers]
        M --> N[Logistic Regression | Random Forest | SVM | Gradient Boosting]
        N --> O[src/model_evaluation.py: Accuracy, F1, ROC-AUC]
        O --> P[Model Selection & Joblib Serialization]
    end
    
    P -->|models/final_model.pkl| Q[src/prediction.py]
    Q -->|Next-Day Prediction & Probabilities| R[(PostgreSQL: predictions)]
    
    P --> S[src/backtesting.py]
    S -->|Strategy Simulation vs Buy & Hold| T[(PostgreSQL: backtest_results)]
    
    G & R & T & P --> U[dashboard/app.py: Streamlit Web Dashboard]
```

---

## 🗄️ Database Design & Entity Relationship (ER) Diagram

The system employs a normalized 6-table schema in PostgreSQL with compound unique constraints, check constraints, foreign keys with cascade deletions, and B-tree indexes for fast time-series retrieval.

```mermaid
erDiagram
    stocks ||--o{ stock_prices : "has daily bars"
    stocks ||--o{ stock_features : "has computed indicators"
    stocks ||--o{ model_results : "has logged evaluations"
    stocks ||--o{ predictions : "has forward predictions"
    stocks ||--o{ backtest_results : "has backtest runs"

    stocks {
        SERIAL stock_id PK
        VARCHAR symbol UK "e.g. RELIANCE.NS"
        VARCHAR company_name
        VARCHAR exchange "NSE"
        VARCHAR sector
        TIMESTAMP created_at
    }

    stock_prices {
        SERIAL price_id PK
        INTEGER stock_id FK
        DATE trade_date "Unique per stock"
        NUMERIC open_price
        NUMERIC high_price
        NUMERIC low_price
        NUMERIC close_price
        BIGINT volume
        TIMESTAMP created_at
    }

    stock_features {
        SERIAL feature_id PK
        INTEGER stock_id FK
        DATE trade_date "Unique per stock"
        NUMERIC daily_return
        NUMERIC sma_10
        NUMERIC sma_20
        NUMERIC sma_50
        NUMERIC ema_10
        NUMERIC ema_20
        NUMERIC volatility
        NUMERIC rsi
        NUMERIC volume_change
        SMALLINT target "1=UP, 0=DOWN"
        TIMESTAMP created_at
    }

    model_results {
        SERIAL result_id PK
        INTEGER stock_id FK
        VARCHAR model_name
        NUMERIC accuracy
        NUMERIC precision_score
        NUMERIC recall_score
        NUMERIC f1_score
        NUMERIC roc_auc
        DATE training_start_date
        DATE training_end_date
        DATE test_start_date
        DATE test_end_date
        TIMESTAMP training_timestamp
    }

    predictions {
        SERIAL prediction_id PK
        INTEGER stock_id FK
        DATE prediction_date
        VARCHAR predicted_direction "UP or DOWN"
        NUMERIC probability_up
        VARCHAR model_name
        TIMESTAMP created_at
    }

    backtest_results {
        SERIAL backtest_id PK
        INTEGER stock_id FK
        VARCHAR model_name
        NUMERIC strategy_return
        NUMERIC buy_hold_return
        NUMERIC max_drawdown
        NUMERIC sharpe_ratio
        DATE start_date
        DATE end_date
        TIMESTAMP created_at
    }
```

---

## 📖 Data Dictionary

| Column Name | Data Type | Formula / Origin | Purpose & Meaning |
| :--- | :--- | :--- | :--- |
| `trade_date` | `DATE` | Exchange Calendar | The official date of the market session (YYYY-MM-DD). |
| `open_price` | `NUMERIC(12,4)` | Market Open | Price of the first executed trade of the session. |
| `high_price` | `NUMERIC(12,4)` | Market High | Maximum price achieved during the session. |
| `low_price` | `NUMERIC(12,4)` | Market Low | Minimum price recorded during the session. |
| `close_price` | `NUMERIC(12,4)` | Market Settlement | Final official closing settlement price. |
| `volume` | `BIGINT` | Cumulative Volume | Total number of equity shares transacted. |
| `daily_return` | `NUMERIC(10,6)` | $(C_t - C_{t-1}) / C_{t-1}$ | Daily percentage price change. |
| `sma_10` | `NUMERIC(12,4)` | 10-day Rolling Mean | Fast short-term trend moving average. |
| `sma_20` | `NUMERIC(12,4)` | 20-day Rolling Mean | Medium-term trend moving average. |
| `sma_50` | `NUMERIC(12,4)` | 50-day Rolling Mean | Slow long-term trend baseline. |
| `ema_10` | `NUMERIC(12,4)` | 10-day Exp Weighted Mean | Exponential average giving higher weight to recent prices. |
| `ema_20` | `NUMERIC(12,4)` | 20-day Exp Weighted Mean | Exponential trend tracking line. |
| `volatility` | `NUMERIC(10,6)` | 20-day Rolling $\sigma(\text{Return})$ | Historical standard deviation measuring market turbulence. |
| `rsi` | `NUMERIC(8,4)` | Wilder's 14-period RSI | Momentum oscillator bounded [0, 100] indicating overbought/oversold. |
| `target` | `SMALLINT` | $(C_{t+1} > C_t) \to \{0, 1\}$ | Supervised classification label (1=UP, 0=DOWN, last row=NaN). |

---

## 🛡️ Time-Series Data Leakage Prevention Audit

To ensure the integrity of the predictive model, strict safeguards have been implemented:
1. **No Random Shuffling:** Time series data is partitioned strictly chronologically at `TEST_START_DATE` (`2025-01-01`).
2. **Scikit-Learn Pipelines:** Feature scaling (`StandardScaler`) is packaged inside a `Pipeline` so that the scaler is fitted **only on training data** and never learns from the test distribution.
3. **TimeSeriesSplit Cross-Validation:** Hyperparameter tuning with `GridSearchCV` uses expanding forward-rolling folds (`TimeSeriesSplit(n_splits=5)`) so validation sets are always chronologically after training folds.
4. **Target Creation vs Feature Generation:** While the target label is formed using `shift(-1)` to identify tomorrow's direction, all features for day $t$ rely exclusively on data available at or before day $t$. The final row has `Target = NaN` and is reserved strictly for tomorrow's prediction.
5. **Backtesting Alignment:** A prediction produced at the close of day $t$ governs the simulated trade position on day $t+1$, ensuring zero lookahead bias.

---

## 📁 Project Directory Layout

```
stock-market-ml-project/
|-- data/
|   |-- raw/                       # Cached raw market downloads
|   |-- processed/                 # Validated and normalized CSVs
|-- notebooks/
|   |-- 01_data_collection.ipynb   # Market data acquisition demo
|   |-- 02_data_cleaning.ipynb     # Validation & cleaning demo
|   |-- 03_eda.ipynb               # Exploratory Data Analysis & visual plots
|   |-- 04_feature_engineering.ipynb# Technical indicators & target derivation
|   |-- 05_model_training.ipynb    # Time-series ML training & tuning
|   |-- 06_backtesting.ipynb       # Strategy simulation vs Buy & Hold
|-- src/
|   |-- __init__.py
|   |-- config.py                  # Centralized configuration & constants
|   |-- logger.py                  # Standardized console & file logging
|   |-- data_collection.py         # Yahoo Finance data ingestion
|   |-- data_validation.py         # Financial & geometric OHLC validation
|   |-- data_cleaning.py           # Normalization & deduplication
|   |-- database.py                # SQLAlchemy PostgreSQL access layer
|   |-- feature_engineering.py     # RSI, Volatility, SMA, EMA, Target
|   |-- model_training.py          # Pipelines, TimeSeriesSplit CV, tuning
|   |-- model_evaluation.py        # Accuracy, Precision, Recall, F1, ROC-AUC
|   |-- prediction.py              # Forward-looking direction prediction
|   |-- backtesting.py             # Strategy simulation, MDD, Sharpe ratio
|-- sql/
|   |-- 01_create_database.sql     # Database creation DDL
|   |-- 02_create_tables.sql       # 6 relational table definitions
|   |-- 03_indexes.sql             # Performance indexes
|   |-- 04_seed_stocks.sql         # Benchmark NSE tickers seed data
|   |-- 05_analysis_queries.sql    # 13 production analytical SQL queries
|-- dashboard/
|   |-- app.py                     # Interactive Streamlit Web Dashboard
|-- tests/
|   |-- __init__.py
|   |-- test_data_validation.py    # Unit tests for data validation
|   |-- test_data_cleaning.py      # Unit tests for data cleaning
|   |-- test_feature_engineering.py# Unit tests for indicators & target
|   |-- test_database.py           # Unit tests for database utilities
|-- docs/
|   |-- beginners_guide.md         # In-depth conceptual guide for beginners
|-- reports/
|   |-- project_report.md          # 18-section academic / portfolio project report
|   |-- interview_questions.md     # 50+ categorized interview questions & answers
|   |-- resume_description.md      # Resume bullet points & portfolio summaries
|-- models/                        # Serialized best model artifacts (.pkl)
|-- .env.example                   # Environment configuration template
|-- .gitignore                     # Git ignore rules
|-- requirements.txt               # Production Python dependencies
|-- setup_database.py              # CLI database schema initializer
|-- run_pipeline.py                # Master automated pipeline runner
|-- README.md                      # Master documentation
```

---

## ⚡ Quickstart & Installation (Windows PowerShell)

### Step 1: Clone Repository & Create Virtual Environment
```powershell
# Navigate to your project directory
cd "d:\vidhi\Data Science\Project 1\stock-market-ml-project"

# Create a Python virtual environment
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 3: Configure PostgreSQL & Environment Variables
1. Open **pgAdmin** and connect to your local PostgreSQL server.
2. Create the database `stock_market_db` (or run `sql/01_create_database.sql`).
3. Copy `.env.example` to `.env` and verify your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
4. In `.env`, ensure the `DATABASE_URL` matches your local PostgreSQL password:
   ```env
   DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/stock_market_db
   TICKER=RELIANCE.NS
   START_DATE=2015-01-01
   TEST_START_DATE=2025-01-01
   TRANSACTION_COST=0.001
   ```

### Step 4: Initialize PostgreSQL Schema
```powershell
python setup_database.py
```

### Step 5: Run the Master End-to-End Pipeline
```powershell
python run_pipeline.py
```

### Step 6: Run the Test Suite
```powershell
python -m pytest tests/ -v
```

### Step 7: Launch the Streamlit Web Dashboard
```powershell
python -m streamlit run dashboard/app.py
```

---

## 📊 Streamlit Dashboard Features

The dashboard provides a dark-themed visual environment:
1. **Market Overview:** Live price KPI cards, daily change deltas, trading volume, and 14-day RSI state.
2. **Price Analysis:** Interactive Plotly charts with configurable SMA 10/20/50 and EMA 10/20 trend overlays.
3. **Technical Indicators:** Visualizations of Wilder's RSI with 30/70 reference bands, rolling volatility, and return distribution histogram.
4. **Direction Prediction:** Next-trading-day predicted direction (UP / DOWN), probability confidence gauge meter, and input feature audit.
5. **Model Leaderboard:** Generalization metrics across Logistic Regression, Random Forest, SVM, and Gradient Boosting models, with Random Forest feature importance bars.
6. **Strategy Backtesting:** Cumulative equity curve comparing the ML strategy against Buy-and-Hold, underwater drawdown series, and annualized Sharpe ratio.
7. **Database Audit:** Real-time SQL record counts across all 6 tables and historical prediction logs.

---

## 🔍 Analytical SQL Queries
Run the queries in `sql/05_analysis_queries.sql` inside pgAdmin Query Tool to perform SQL analysis:
- All-time high/low closing prices with timestamps.
- Annual average closing prices and volume trends.
- Statistical distribution of daily returns (mean, volatility, max gain, max loss).
- Model evaluation leaderboard comparisons.
- Strategy backtest summary vs Buy & Hold.

---

## 🧪 Testing
Run the automated test suite with pytest:
```powershell
python -m pytest tests/ -v
```
All unit tests validate data validation rules, cleaning routines, indicator calculations, RSI bounds [0, 100], and time-series target generation without requiring active external network connections.
