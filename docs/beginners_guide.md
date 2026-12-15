# Beginner's Conceptual Guide to Stock Market Data Science & Machine Learning

Welcome to the **Stock Market ML Analytics** guide! This document is designed for students, beginners, and aspiring Data Scientists to understand the foundational financial, mathematical, statistical, and software concepts powering this project.

---

## 1. Financial & Market Data Fundamentals

### What is Stock Market Data?
A stock represents fractional ownership in a publicly traded corporation. Market participants buy and sell shares on financial exchanges (such as the **National Stock Exchange of India - NSE**). As transactions occur, trading systems record prices at regular intervals (ticks, minutes, or daily aggregates).

### What is OHLCV?
Daily market data is structured into 5 core price/volume measurements known as **OHLCV**:
- **Open (O):** The price of the very first executed transaction when the market opens (9:15 AM IST for NSE).
- **High (H):** The highest transaction price recorded throughout the trading session.
- **Low (L):** The lowest transaction price recorded throughout the trading session.
- **Close (C):** The final settlement price when the market closes (3:30 PM IST).
- **Volume (V):** The total number of shares transacted between buyers and sellers during the day.

### Why Predict Direction (Classification) Instead of Exact Price (Regression)?
Predicting an exact future price (e.g., *"Tomorrow Reliance will close at ₹2,945.75"*) is mathematically noisy, non-stationary, and prone to compounding error. In contrast, financial decision-making primarily hinges on **directional movement** (is the price likely to go **UP** or **DOWN**?). 
By framing the problem as **Binary Classification**, we model the probability of an upward versus downward close, which aligns directly with trading rules (e.g., go long vs. stay in cash).

---

## 2. Quantitative Feature Engineering

### What is a Feature?
In machine learning, a **feature** is an informative, measurable property derived from raw data that helps an algorithm detect underlying patterns.

### Daily Return
$$\text{Daily Return}_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}}$$
*Intuition:* Measures the relative percentage change from one day to the next, normalizing prices across different eras.

### Simple Moving Average (SMA)
$$\text{SMA}_N(t) = \frac{1}{N} \sum_{i=0}^{N-1} \text{Close}_{t-i}$$
*Intuition:* Computes the arithmetic average over rolling windows (e.g., 10, 20, 50 days). It filters out daily market noise to reveal the broader trend.

### Exponential Moving Average (EMA)
$$\text{EMA}_N(t) = \alpha \cdot \text{Close}_t + (1 - \alpha) \cdot \text{EMA}_N(t-1), \quad \alpha = \frac{2}{N+1}$$
*Intuition:* Unlike SMA where every day in the window has equal weight, EMA assigns exponentially higher weight to recent prices. It responds more rapidly to emerging market momentum.

### Rolling Volatility
$$\sigma_{20}(t) = \sqrt{\frac{1}{19} \sum_{i=0}^{19} (\text{Return}_{t-i} - \bar{\text{Return}})^2}$$
*Intuition:* Measures the standard deviation (spread) of daily returns over the past 20 trading days. High volatility indicates turbulent price swings; low volatility indicates calm, steady trends.

### Relative Strength Index (RSI 14)
RSI is a bounded momentum oscillator ranging from $0$ to $100$.
- **Why convert negative delta to positive loss?**
  When price drops, $\Delta = \text{Close}_t - \text{Close}_{t-1} < 0$. By taking $\text{Loss} = -\Delta$, loss becomes a **positive magnitude**. This allows us to independently average upward gains and downward losses as positive quantities and compute the Relative Strength ratio:
  $$\text{RS} = \frac{\text{Average Gain}}{\text{Average Loss}}, \quad \text{RSI} = 100 - \frac{100}{1 + \text{RS}}$$
- **Conventional Bands:**
  - $\text{RSI} < 30$: Potentially *oversold* (selling pressure may be exhausted).
  - $\text{RSI} > 70$: Potentially *overbought* (buying momentum may be extended).

---

## 3. Machine Learning & Preventing Data Leakage

### What is Data Leakage?
Data leakage occurs when information from outside the training dataset (specifically from the future or from the test set) is inadvertently used to build or scale the model. In time-series problems, leakage creates an illusion of high accuracy that completely collapses in live deployment.

### Why Chronological Train/Test Splitting?
Standard machine learning often randomly shuffles data:
```python
# PROHIBITED in Time Series! Causes lookahead leakage:
train_test_split(df, shuffle=True)
```
In finance, tomorrow's price is influenced by yesterday's history. Random shuffling leaks future market regimes into the past. We strictly split chronologically:
- **Training Set:** Historical data before `2025-01-01`.
- **Test Set:** Unseen data from `2025-01-01` onwards.

### Why TimeSeriesSplit for Cross-Validation?
Instead of standard K-Fold CV (which randomly partitions folds), `TimeSeriesSplit` uses **expanding forward windows**:
- Fold 1: Train on [Year 1], Validate on [Year 2]
- Fold 2: Train on [Year 1 + 2], Validate on [Year 3]
- Fold 3: Train on [Year 1 + 2 + 3], Validate on [Year 4]
The model is always validated on future data relative to its training fold.

### Why Scikit-Learn Pipelines & StandardScaler?
Algorithms like Logistic Regression and Support Vector Machines require features to be standardized (mean=0, variance=1).
If you scale the whole dataset before splitting, the test set mean leaks into the scaler!
By encapsulating `StandardScaler()` and the classifier inside a `Pipeline()`, transformations are fitted **only on the training split** and applied to the test split.

---

## 4. Backtesting & Algorithmic Strategy Simulation

### What is Backtesting?
Backtesting simulates how a defined algorithmic trading strategy would have performed historically over unseen out-of-sample data.

### Assumptions in Our Backtest:
1. **Signal Generation:** At day $t$'s close, the model generates a signal for day $t+1$.
2. **Execution:** If Signal = 1 (UP), hold a long position for day $t+1$; if Signal = 0 (DOWN), remain in cash (zero return).
3. **Transaction Costs:** Deducts a realistic fee (default: $0.10\%$) whenever a trade transition occurs ($0 \to 1$ or $1 \to 0$).
4. **Benchmark:** Compares strategy cumulative returns against a passive **Buy and Hold** baseline.

### Maximum Drawdown (MDD)
Measures the maximum peak-to-trough percentage decline in portfolio equity. It quantifies the worst-case historical loss an investor would have endured.

### Sharpe Ratio
$$\text{Sharpe Ratio} = \frac{\bar{R}_{\text{strategy}} - R_f}{\sigma_{\text{strategy}}} \times \sqrt{252}$$
Quantifies excess return earned per unit of total risk (volatility), annualized for the 252 trading days in an Indian calendar year.

---

## 5. Software Architecture: Why PostgreSQL & Streamlit?

- **PostgreSQL:** An ACID-compliant relational database. It ensures data integrity, unique constraints on `(stock_id, trade_date)`, and high-speed indexing for large historical datasets.
- **SQLAlchemy:** Python SQL toolkit and Object Relational Mapper that abstracts database connections and manages pooled transactions safely.
- **Streamlit:** Fast, Pythonic framework for rendering rich, interactive reactive web dashboards without requiring complex frontend JavaScript builds.
