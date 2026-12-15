# Comprehensive Project Report: Stock Market Analytics & ML Direction Prediction System

---

## 1. Introduction
Financial markets represent complex, dynamic, and non-stationary time-series environments. Modern quantitative trading and data science leverage historical price data, statistical metrics, and machine learning models to detect subtle momentum patterns and support risk-managed decision-making. 

This project establishes a complete, modular, and production-ready Data Science system that collects historical market data (default: **RELIANCE.NS** on the National Stock Exchange of India), validates and cleans it, stores structured records in a relational PostgreSQL database, engineers technical indicators, trains leakage-free classification models to predict next-trading-day direction, backtests strategies against passive benchmarks, and presents interactive insights via a Streamlit web application.

---

## 2. Problem Statement
Stock prices are governed by numerous macroeconomic, corporate, and behavioral factors, making exact point-price forecasting extremely volatile and susceptible to massive error accumulation. 

Instead of attempting exact regression forecasting, this project frames the problem as **Binary Direction Classification**:
$$\text{Target}_t = \begin{cases} 1 \text{ (UP)} & \text{if } \text{Close}_{t+1} > \text{Close}_t \\ 0 \text{ (DOWN)} & \text{if } \text{Close}_{t+1} \le \text{Close}_t \end{cases}$$

The objective is to determine whether supervised learning algorithms trained on historical price action and technical indicators can identify directional tendencies with greater precision than random guessing, while avoiding lookahead data leakage.

---

## 3. Project Objectives
1. **Automated Market Data Collection:** Fetch historical daily OHLCV prices from Yahoo Finance for configured NSE equities.
2. **Data Validation & Quality Assurance:** Enforce strict financial geometric constraints (`High >= Low`, `High >= Open`, `Volume >= 0`).
3. **Pristine Data Cleaning:** Normalize column names, strip timezone anomalies, deduplicate records, and handle missing values without forward-imputation.
4. **Relational Database Engineering:** Implement a normalized 6-table PostgreSQL schema via SQLAlchemy with connection pooling and idempotent upsert operations.
5. **Quantitative Feature Engineering:** Calculate Wilder's 14-period RSI, 20-day rolling historical volatility, and multi-span SMAs and EMAs.
6. **Time-Series Machine Learning:** Implement Logistic Regression, Support Vector Classifiers, and Random Forest models inside scikit-learn `Pipeline` architectures.
7. **Strict Leakage Prevention:** Enforce chronological train/test splitting (`TEST_START_DATE`) and expanding `TimeSeriesSplit` cross-validation.
8. **Algorithmic Backtesting:** Simulate a rule-based long/cash strategy against a Buy-and-Hold benchmark including 0.10% transaction friction.
9. **Interactive Dashboard:** Deploy a multi-tab Streamlit dashboard with Plotly charts, confidence gauges, and database diagnostics.
10. **Comprehensive Test Suite:** Author unit tests with `pytest` for validation, indicators, and schema compatibility.

---

## 4. Dataset & Data Source
- **Primary Instrument:** `RELIANCE.NS` (Reliance Industries Ltd)
- **Exchange:** National Stock Exchange of India (NSE)
- **Data Frequency:** Daily OHLCV Price Bars
- **Coverage:** 2015 to Present (10+ years, ~2,700+ trading days)
- **Data Source:** Yahoo Finance via the `yfinance` Python interface

---

## 5. Data Collection (`src/data_collection.py`)
Data collection retrieves unadjusted OHLCV bars to maintain true transaction values. The module flattens multi-index columns returned by modern API versions, validates non-empty responses, standardizes column headers, and exports a raw backup to `data/raw/`.

---

## 6. Data Validation & Cleaning (`src/data_validation.py`, `src/data_cleaning.py`)
Financial data must satisfy strict geometric and chronological rules:
1. **Geometric Rules:**
   - $\text{High} \ge \text{Low}$
   - $\text{High} \ge \text{Open}$ and $\text{High} \ge \text{Close}$
   - $\text{Low} \le \text{Open}$ and $\text{Low} \le \text{Close}$
   - $\text{Open, High, Low, Close} > 0$ and $\text{Volume} \ge 0$
2. **Chronological Rules:**
   - Trade dates must be strictly ascending.
   - Duplicate calendar dates are resolved by preserving the final verified settlement bar.
3. **Leakage Prevention in Cleaning:**
   - No backward filling (`bfill`) is permitted, as backward imputation leaks future prices into past observations.

---

## 7. Database Design & PostgreSQL Schema (`sql/*.sql`, `src/database.py`)
The system utilizes a 6-table relational architecture in PostgreSQL (`stock_market_db`):
- `stocks`: Master registry of tracked symbols and metadata.
- `stock_prices`: Validated historical daily price bars with compound unique constraint `(stock_id, trade_date)`.
- `stock_features`: Computed technical indicators and direction labels.
- `model_results`: Logged out-of-sample evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
- `predictions`: Forward-looking next-day direction forecasts and confidence probabilities.
- `backtest_results`: Strategy simulation returns, maximum drawdown, and Sharpe ratios.

---

## 8. Exploratory Data Analysis (EDA)
Exploratory analysis performed in `notebooks/03_eda.ipynb` reveals:
- **Price Regimes:** Extended bull markets punctuated by sharp macroeconomic corrections (e.g. March 2020).
- **Return Distribution:** Daily returns exhibit mild positive skewness and excess kurtosis (fat tails), characteristic of real-world equity markets.
- **Volume Correlation:** Volume surges typically coincide with sharp directional trend breaks and earnings announcements.

---

## 9. Feature Engineering & Mathematics (`src/feature_engineering.py`)
1. **Daily Return:** $\text{Return}_t = (\text{Close}_t - \text{Close}_{t-1}) / \text{Close}_{t-1}$
2. **Simple Moving Averages:** Rolling arithmetic mean for $N \in \{10, 20, 50\}$.
3. **Exponential Moving Averages:** Weighted mean with decay $\alpha = 2 / (N + 1)$ for $N \in \{10, 20\}$.
4. **Historical Volatility:** 20-day rolling sample standard deviation of daily returns.
5. **Relative Strength Index (RSI 14):** 
   - Exponential smoothing of positive gains ($\Delta > 0$) and positive loss magnitudes ($-\Delta > 0$).
   - $\text{RS} = \text{AvgGain} / \text{AvgLoss}$, $\text{RSI} = 100 - (100 / (1 + \text{RS}))$.
6. **Binary Direction Target:** $\text{Target}_t = (\text{Close}_{t+1} > \text{Close}_t) \to \{0, 1\}$.

---

## 10. Machine Learning Methodology (`src/model_training.py`)
- **Leakage-Free Splitting:** Strict chronological partition at `TEST_START_DATE = 2025-01-01`.
- **Pre-processing Pipelines:** `StandardScaler` is wrapped inside scikit-learn `Pipeline` objects to ensure scaling parameters are calculated exclusively on training partitions.
- **Candidate Models:**
  1. *Logistic Regression:* L2-regularized linear baseline with calibrated probabilities.
  2. *Support Vector Classifier (SVC):* Radial Basis Function (RBF) kernel mapping non-linear interactions.
  3. *Random Forest Classifier:* Bagged ensemble of 100 decision trees mitigating variance and overfitting.
- **Cross-Validation:** `TimeSeriesSplit(n_splits=5)` forward-expanding validation folds.

---

## 11. Model Evaluation & Selection (`src/model_evaluation.py`)
Models are evaluated on the unseen test set using multiple metrics:
- **Accuracy:** Overall proportion of correct direction predictions.
- **Precision:** $\text{TP} / (\text{TP} + \text{FP})$ (Reliability of positive "UP" signals).
- **Recall:** $\text{TP} / (\text{TP} + \text{FN})$ (Ability to capture upward market days).
- **F1-Score:** Harmonic mean of precision and recall, serving as primary selection criterion.
- **ROC-AUC:** Area under the ROC curve measuring class separation capability across thresholds.

---

## 12. Historical Backtesting (`src/backtesting.py`)
The algorithmic strategy is backtested strictly on the test set:
- **Rule:** Long position when predicted signal is UP (1); Cash position when DOWN (0).
- **Execution Timing:** Signal generated at close of day $t$ governs position on day $t+1$.
- **Friction:** Deducts $0.10\%$ transaction cost per position flip.
- **Risk Metrics:** Compounded cumulative return, Maximum Drawdown (MDD), and Annualized Sharpe Ratio ($R_f = 6\%$).

---

## 13. Streamlit Dashboard (`dashboard/app.py`)
The interactive application features 6 specialized views:
1. *Market Overview:* Real-time price, return delta, volume, and RSI status cards.
2. *Price Analysis:* Interactive Plotly candlestick/line charts with multi-SMA/EMA overlays.
3. *Technical Indicators:* RSI with 30/70 reference bands, rolling volatility, and return distribution histogram.
4. *ML Prediction:* Next-day direction card, probability confidence gauge, and input feature values.
5. *Model Leaderboard:* Out-of-sample performance table and Random Forest feature importances.
6. *Strategy Backtesting:* Strategy vs Buy & Hold equity curve and underwater drawdown chart.
7. *Database Diagnostics:* Live SQL record counts and prediction audit history.

---

## 14. Results Framework
*Note: Exact metrics are dynamically produced upon pipeline execution.*
Running `python run_pipeline.py` executes the entire workflow and outputs verifiable metrics to console, CSV (`reports/model_results.csv`), and PostgreSQL (`model_results` table).

---

## 15. Limitations
1. **Market Noise:** Daily price movements contain high stochasticity and idiosyncratic corporate shocks not captured solely by technical indicators.
2. **Transaction Slippage:** Real-world execution involves bid-ask spread and market impact during large orders.
3. **Macroeconomic Shocks:** Exogenous geopolitical events cannot be anticipated solely from price-volume history.

---

## 16. Future Scope
- Integration of alternative data (corporate earnings calendar, interest rates, macroeconomic indices).
- Expansion to cross-asset universe and multi-stock portfolio optimization.
- Execution latency modeling and paper-trading webhook integrations.

---

## 17. Conclusion
This project demonstrates an end-to-end, professionally engineered Data Science architecture. By combining relational database persistence, strict time-series data hygiene, scikit-learn machine learning pipelines, out-of-sample backtesting, and interactive Streamlit dashboards, it provides a solid foundation for quantitative equity research and financial machine learning.

---

## 18. Financial Disclaimer
**This project is for educational and analytical purposes only. It uses historical market data to demonstrate data science, software engineering, and machine-learning techniques. Predictions and historical backtests do not guarantee future performance and should never be interpreted as financial or investment advice.**
