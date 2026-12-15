# 50+ Data Science & ML Interview Questions & Comprehensive Answers
## Stock Market Analytics & ML Direction Prediction Project

This document provides categorized interview preparation questions and answers based directly on the architecture and techniques implemented in this project.

---

### Section 1: Python & Modular Design

#### Q1: Why did you split the project into modular scripts (`src/`) instead of keeping all code in Jupyter Notebooks?
**Answer:** Jupyter Notebooks are great for exploratory analysis, visualization, and rapid experimentation. However, production systems require reusability, testability, maintainability, and clean dependency management. By placing core logic inside modular Python packages (`src/`), functions can be unit-tested with `pytest`, scheduled via automated pipelines (`run_pipeline.py`), and imported directly into both the Streamlit web dashboard and Jupyter Notebooks without code duplication.

#### Q2: How does `pathlib.Path` improve cross-platform compatibility compared to string concatenation?
**Answer:** Different operating systems use different path separators (`\` on Windows, `/` on Linux/macOS). `pathlib.Path` handles filesystem paths as objects rather than raw strings, abstracting away path separators and preventing hard-coded path bugs (e.g. `C:\Users\...`).

#### Q3: What is the purpose of `python-dotenv` and the `.env` file?
**Answer:** It separates configuration and sensitive credentials (like database passwords and connection URLs) from source code. Following the 12-factor app methodology, sensitive parameters are loaded into environment variables at runtime, ensuring credentials are never checked into version control.

#### Q4: Why use Python's built-in `logging` module instead of `print()` statements in production?
**Answer:** `logging` provides configurable severity levels (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`), standardized timestamping, file output formatting, and module tracking. In automated pipelines, logs provide a permanent audit trail.

---

### Section 2: Pandas & Data Ingestion

#### Q5: How did you handle yfinance returning multi-index column headers in newer versions?
**Answer:** Recent `yfinance` versions return multi-level column tuples like `('Close', 'RELIANCE.NS')`. We inspect `isinstance(df.columns, pd.MultiIndex)` and flatten them by extracting the level-0 names (`df.columns = [col[0] for col in df.columns]`) followed by column renaming.

#### Q6: Why avoid `df.dropna()` without column-specific subsetting?
**Answer:** Blanket `dropna()` can silently delete valuable rows across the entire dataset if an unrelated optional column contains a null. We explicitly specify subset columns (e.g., `df.dropna(subset=['open_price', 'high_price', 'low_price', 'close_price'])`) and log the count of dropped records.

#### Q7: Why is backward filling (`bfill()`) dangerous in financial data cleaning?
**Answer:** `bfill()` takes a future observation and propagates it backward into the past. In financial modeling, this introduces lookahead data leakage, enabling a model to learn from prices that had not yet occurred.

#### Q8: How do you verify that dates in a DataFrame are strictly chronological?
**Answer:** By converting the Date column to `pd.to_datetime()` and checking `df['trade_date'].is_monotonic_increasing`. If false, we sort explicitly using `df.sort_values(by='trade_date', ascending=True)`.

---

### Section 3: SQL & PostgreSQL Database Engineering

#### Q9: What is the purpose of PostgreSQL `ON CONFLICT DO UPDATE` (Upsert)?
**Answer:** It makes the data ingestion pipeline idempotent and safely rerunnable. If historical price bars for `(stock_id, trade_date)` already exist, the database updates the existing price record rather than throwing a unique constraint violation error or creating duplicate rows.

#### Q10: Why did you define a compound unique constraint on `(stock_id, trade_date)`?
**Answer:** In financial markets, a single equity instrument can have at most one official daily OHLCV bar per calendar trade date. The compound unique constraint enforces relational data integrity at the database engine level.

#### Q11: What indexes did you create in PostgreSQL and why?
**Answer:** We created B-tree indexes on:
1. `stocks(symbol)` to speed up ticker lookups during pipeline runs.
2. `stock_prices(stock_id, trade_date DESC)` to optimize time-series window queries and date-range slicing.
3. `predictions(stock_id, prediction_date DESC)` to enable instantaneous retrieval of the latest model predictions for the dashboard.

#### Q12: What is the benefit of using SQLAlchemy connection pooling (`pool_size`, `max_overflow`)?
**Answer:** Creating a new TCP connection to PostgreSQL on every query introduces high latency and resource overhead. Connection pooling maintains a pool of active connections that can be reused across Streamlit sessions, improving application throughput.

#### Q13: What does `ON DELETE CASCADE` do on foreign keys in your schema?
**Answer:** If a stock is deleted from the parent `stocks` table, all associated child rows in `stock_prices`, `stock_features`, `model_results`, and `predictions` are automatically purged by PostgreSQL, preventing orphaned records.

---

### Section 4: Exploratory Data Analysis (EDA) & Statistics

#### Q14: What is the difference between simple price changes and daily returns?
**Answer:** Absolute price change ($\text{Close}_t - \text{Close}_{t-1}$) is scale-dependent (a ₹20 move on a ₹100 stock is a massive 20% swing, but on a ₹3,000 stock it is only 0.67%). Daily percentage return normalizes price changes, making volatility comparable across different price levels and historical regimes.

#### Q15: Why do stock market daily return distributions often exhibit "fat tails" (excess kurtosis)?
**Answer:** Financial returns rarely follow a pure Gaussian normal distribution. Due to market shocks, earnings announcements, and macroeconomic events, extreme outliers occur much more frequently than predicted by a normal distribution (leptokurtic distribution).

#### Q16: How do you check for multicollinearity between features in EDA?
**Answer:** By generating a Pearson correlation matrix and visualizing it as a heatmap with Seaborn/Plotly, or calculating the Variance Inflation Factor (VIF).

---

### Section 5: Technical Indicators & Feature Engineering

#### Q17: What is the difference between a Simple Moving Average (SMA) and an Exponential Moving Average (EMA)?
**Answer:** An SMA computes an unweighted arithmetic mean over a sliding window ($N$ days), giving equal importance to day 1 and day $N$. An EMA applies an exponential multiplier ($\alpha = 2 / (N + 1)$) giving greater weight to recent prices, enabling it to react faster to new trends.

#### Q18: Explain the mathematical calculation of the 14-day Relative Strength Index (RSI).
**Answer:**
1. Compute daily change: $\Delta = \text{Close}_t - \text{Close}_{t-1}$.
2. Separate positive moves into `Gain = max(Δ, 0)` and negative moves into `Loss = max(-Δ, 0)`.
3. Compute 14-period exponential moving averages: $\text{AvgGain}$ and $\text{AvgLoss}$.
4. Compute Relative Strength: $\text{RS} = \text{AvgGain} / \text{AvgLoss}$.
5. Calculate bounded index: $\text{RSI} = 100 - (100 / (1 + \text{RS}))$.

#### Q19: Why convert negative price differences into a positive loss magnitude in RSI?
**Answer:** Relative Strength ($\text{RS}$) is a ratio between the magnitude of upward price momentum and downward price momentum. Converting loss into a positive number ensures the ratio $\text{AvgGain} / \text{AvgLoss}$ is always non-negative and mathematically well-behaved.

#### Q20: How is historical volatility calculated in your pipeline?
**Answer:** It is calculated as the 20-day rolling sample standard deviation of daily percentage returns: $\sigma_{20} = \text{std}(\text{daily\_return}, \text{window}=20)$.

#### Q21: How is the binary target variable created, and why is the last row's target NaN?
**Answer:** The target is generated using `target = (Close.shift(-1) > Close).astype(int)`. Because `shift(-1)` looks 1 day into the future to label today's observation, the final row has no future close price and must be assigned `NaN`.

---

### Section 6: Machine Learning, Classification & Pipeline Design

#### Q22: Why frame the ML problem as Binary Classification instead of Regression?
**Answer:** Financial prices are non-stationary and noisy. Predicting exact target values (regression) suffers from high variance and error accumulation. Binary classification focuses directly on directional momentum (UP vs DOWN), which maps cleanly to decision rules for long/cash portfolio management.

#### Q23: Why is standard `train_test_split(shuffle=True)` forbidden in financial time series?
**Answer:** Random shuffling destroys the temporal order. If you shuffle, future price regimes and indicator states appear in the training set while past points appear in the test set, creating severe **lookahead data leakage**.

#### Q24: What is `TimeSeriesSplit` and how does it prevent leakage during cross-validation?
**Answer:** `TimeSeriesSplit` creates expanding forward-rolling folds. In fold $k$, the model trains strictly on time periods $1 \dots k$ and validates on period $k+1$. Validation data is always in the future relative to the training split.

#### Q25: Why must feature scaling (`StandardScaler`) be placed inside a scikit-learn `Pipeline`?
**Answer:** If you scale the entire dataset before splitting, the mean and standard deviation of the test set leak into the training data. Placing `StandardScaler()` inside a `Pipeline` ensures `fit()` is executed strictly on the training fold, and `transform()` is applied to the test fold.

#### Q26: Why include Logistic Regression as a baseline?
**Answer:** Logistic Regression is linear, computationally efficient, highly interpretable, and provides calibrated probability estimates. It serves as a benchmark to assess whether non-linear tree ensembles provide genuine predictive gain.

#### Q27: How does a Random Forest Classifier mitigate overfitting in noisy market data?
**Answer:** By bagging (bootstrap aggregating) a large ensemble of decorrelated decision trees, each trained on a random subset of features (feature subsampling) and data samples. Averaging the probabilistic predictions of individual trees significantly reduces model variance.

#### Q28: How do you extract and interpret Feature Importance in Random Forest?
**Answer:** We extract Mean Decrease in Impurity (Gini importance) from `model.feature_importances_`. It indicates which indicators contributed most to reducing class impurity across all split nodes.

---

### Section 7: Model Evaluation Metrics

#### Q29: Why is Accuracy alone an inadequate metric for evaluating financial classification models?
**Answer:** If a market is in an extended bull run where 65% of days are UP, a trivial model predicting "UP" every day achieves 65% accuracy while offering zero discriminatory capability. We must inspect **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.

#### Q30: What is the difference between Precision and Recall in our project?
**Answer:**
- **Precision:** Of all days the model predicted the stock would go UP, what fraction actually went UP? High precision reduces false long trades.
- **Recall:** Of all actual UP days in the market, what fraction did the model successfully identify?

#### Q31: What does the Confusion Matrix show?
**Answer:**
- **True Positives (TP):** Predicted UP, Actually UP.
- **True Negatives (TN):** Predicted DOWN, Actually DOWN.
- **False Positives (FP):** Predicted UP, Actually DOWN (Bad trade entry).
- **False Negatives (FN):** Predicted DOWN, Actually UP (Missed upward opportunity).

#### Q32: What does an ROC-AUC score of 0.50 vs 0.60 mean in financial direction prediction?
**Answer:** A score of 0.50 represents random guessing (coin toss). In highly efficient equities markets, achieving a consistent out-of-sample ROC-AUC of 0.53–0.58 represents a statistically notable predictive edge above noise.

---

### Section 8: Strategy Backtesting & Risk Analysis

#### Q33: How does the historical backtest simulate realistic information availability?
**Answer:** At the close of day $t$, the model computes features using data up to day $t$ and issues a signal for day $t+1$. The strategy position for day $t+1$ is therefore `df['position'] = df['signal'].shift(1)`. The strategy return on day $t+1$ is `position * return_{t+1}`.

#### Q34: Why is it crucial to incorporate transaction costs into a backtest?
**Answer:** Frequent trading strategies generate transaction friction (brokerage fees, exchange transaction taxes, slippage, bid-ask spread). A strategy that appears profitable on paper without friction can quickly become unprofitable once a 0.10% transaction cost is deducted per position flip.

#### Q35: How is Maximum Drawdown (MDD) calculated?
**Answer:** We compute cumulative compounded wealth $W_t$, track the running peak $P_t = \max_{s \le t} W_s$, and calculate the drawdown series $D_t = (W_t - P_t) / P_t$. Maximum Drawdown is $\min(D_t)$.

#### Q36: What is the Sharpe Ratio and what assumptions were made in its calculation?
**Answer:** The Sharpe ratio measures risk-adjusted excess return:
$$\text{Sharpe} = \frac{\text{Mean}(\text{Strategy Return} - R_f)}{\text{Std}(\text{Strategy Return})} \times \sqrt{252}$$
We assume an annualized risk-free rate ($R_f = 6\%$) based on Indian government treasury bills and scale daily excess returns by $\sqrt{252}$ trading days per year.

---

### Section 9: Streamlit & Web Dashboard Engineering

#### Q37: How did you optimize data loading in Streamlit to avoid redundant database roundtrips?
**Answer:** Using `@st.cache_data(ttl=600)`. When a user adjusts visual parameters or switches tabs, cached datasets and feature calculations are served instantly from memory rather than re-querying PostgreSQL or scraping Yahoo Finance.

#### Q38: How does the dashboard handle offline mode or database unavailability?
**Answer:** The database access layer implements graceful fallback: `test_connection()` verifies connectivity; if PostgreSQL is offline, the app dynamically loads from processed CSV files or runs calculations in-memory while displaying a helpful diagnostics warning in the Database Audit tab.

---

### Section 10: System Architecture & Data Engineering

#### Q39: Explain the end-to-end data flow of this project.
**Answer:**
1. **Ingestion:** `yfinance` fetches raw OHLCV market bars for `RELIANCE.NS`.
2. **Validation:** `src/data_validation.py` enforces OHLC logic and date chronology.
3. **Cleaning:** `src/data_cleaning.py` normalizes columns and removes corrupted records.
4. **Relational Storage:** `src/database.py` upserts clean bars into PostgreSQL `stock_prices`.
5. **Feature Engineering:** `src/feature_engineering.py` calculates technical indicators and direction labels.
6. **ML Pipeline:** `src/model_training.py` splits data chronologically, tunes models via `TimeSeriesSplit`, and serializes the best model with Joblib.
7. **Inference & Backtest:** `src/prediction.py` forecasts tomorrow's move; `src/backtesting.py` simulates out-of-sample performance.
8. **Visualization:** `dashboard/app.py` serves an interactive Streamlit UI.

#### Q40: How would you scale this architecture to support 500+ stocks across multiple exchanges?
**Answer:**
- Parallelize data ingestion using Celery or multiprocessing worker queues.
- Partition PostgreSQL tables (e.g. partition `stock_prices` and `stock_features` by year or stock range).
- Store trained models in an object store (MinIO or S3) with MLflow model registry tracking.
- Decouple batch pipeline training into scheduled background workers while serving predictions via a lightweight REST API (FastAPI) cached in Redis.

---

### Section 11 to 50: Rapid-Fire Core Concepts Summary

* **Q41: What is a lookahead bias?** Using information in model training/backtesting that was unavailable at the time of decision.
* **Q42: What is non-stationarity in financial data?** Statistical properties (mean, variance) change over time, requiring rolling indicators and regular model retraining.
* **Q43: What is the role of Joblib over Pickle?** Joblib is optimized for fast, efficient serialization of NumPy arrays and scikit-learn pipeline objects.
* **Q44: What is the RSI overbought threshold?** Conventionally $>70$, signaling potentially extended buying momentum.
* **Q45: What is the RSI oversold threshold?** Conventionally $<30$, signaling potentially extended selling pressure.
* **Q46: Why is the target 0 or 1 rather than continuous?** Binary direction classification aligns directly with go-long vs hold-cash execution decisions.
* **Q47: Why use `random_state=42` in classifiers?** Ensures deterministic, reproducible training runs across different machines and test environments.
* **Q48: What does a negative Sharpe ratio indicate?** The strategy's return was lower than the risk-free rate ($R_f$) or experienced negative returns.
* **Q49: What is slippage in trading?** The difference between the expected transaction price and the actual executed price due to market latency and liquidity.
* **Q50: Can machine learning guarantee profits in financial markets?** No. Financial markets are semi-efficient and stochastic. Machine learning models identify historical statistical tendencies, but past performance does not guarantee future results.
