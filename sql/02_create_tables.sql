






-- Drop existing tables to ensure pristine schema alignment
DROP TABLE IF EXISTS backtest_results CASCADE;
DROP TABLE IF EXISTS predictions CASCADE;
DROP TABLE IF EXISTS model_results CASCADE;
DROP TABLE IF EXISTS stock_features CASCADE;
DROP TABLE IF EXISTS stock_prices CASCADE;
DROP TABLE IF EXISTS stocks CASCADE;

-- 1. STOCKS TABLE: Central directory of tracked tickers
CREATE TABLE IF NOT EXISTS stocks (
    stock_id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL UNIQUE,
    company_name VARCHAR(150) NOT NULL,
    exchange VARCHAR(20) NOT NULL DEFAULT 'NSE',
    sector VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE stocks IS 'Master reference table for tracked equity instruments';

-- 2. STOCK_PRICES TABLE: Clean historical OHLCV price bars
CREATE TABLE IF NOT EXISTS stock_prices (
    price_id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    trade_date DATE NOT NULL,
    open_price NUMERIC(12, 4) NOT NULL CHECK (open_price >= 0),
    high_price NUMERIC(12, 4) NOT NULL CHECK (high_price >= 0),
    low_price NUMERIC(12, 4) NOT NULL CHECK (low_price >= 0),
    close_price NUMERIC(12, 4) NOT NULL CHECK (close_price >= 0),
    volume BIGINT NOT NULL CHECK (volume >= 0),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_stock_trade_date UNIQUE (stock_id, trade_date),
    CONSTRAINT chk_price_logic CHECK (
        high_price >= low_price AND
        high_price >= open_price AND
        high_price >= close_price AND
        low_price <= open_price AND
        low_price <= close_price
    )
);

COMMENT ON TABLE stock_prices IS 'Daily historical market prices validated for logical consistency';

-- 3. STOCK_FEATURES TABLE: Engineered technical indicators and binary target
CREATE TABLE IF NOT EXISTS stock_features (
    feature_id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    trade_date DATE NOT NULL,
    daily_return NUMERIC(14, 6),
    sma_10 NUMERIC(14, 4),
    sma_20 NUMERIC(14, 4),
    sma_50 NUMERIC(14, 4),
    ema_10 NUMERIC(14, 4),
    ema_20 NUMERIC(14, 4),
    volatility NUMERIC(14, 6),
    rsi NUMERIC(10, 4),
    volume_change NUMERIC(14, 6),
    target SMALLINT CHECK (target IN (0, 1) OR target IS NULL),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_stock_feature_date UNIQUE (stock_id, trade_date)
);

COMMENT ON TABLE stock_features IS 'Computed technical indicators and next-day direction target';

-- 4. MODEL_RESULTS TABLE: Evaluation metrics from out-of-sample testing
CREATE TABLE IF NOT EXISTS model_results (
    result_id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    model_name VARCHAR(100) NOT NULL,
    accuracy NUMERIC(6, 4) NOT NULL,
    precision_score NUMERIC(6, 4) NOT NULL,
    recall_score NUMERIC(6, 4) NOT NULL,
    f1_score NUMERIC(6, 4) NOT NULL,
    roc_auc NUMERIC(6, 4),
    training_start_date DATE NOT NULL,
    training_end_date DATE NOT NULL,
    test_start_date DATE NOT NULL,
    test_end_date DATE NOT NULL,
    training_timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE model_results IS 'Out-of-sample evaluation performance metrics for candidate ML models';

-- 5. PREDICTIONS TABLE: Next-trading-day direction predictions
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    prediction_date DATE NOT NULL,
    predicted_direction VARCHAR(10) NOT NULL CHECK (predicted_direction IN ('UP', 'DOWN')),
    probability_up NUMERIC(6, 4) NOT NULL CHECK (probability_up >= 0 AND probability_up <= 1),
    model_name VARCHAR(100) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE predictions IS 'Generated forward-looking directional predictions with associated confidence probabilities';

-- 6. BACKTEST_RESULTS TABLE: Performance metrics from historical strategy simulation
CREATE TABLE IF NOT EXISTS backtest_results (
    backtest_id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    model_name VARCHAR(100) NOT NULL,
    strategy_return NUMERIC(8, 4) NOT NULL,
    buy_hold_return NUMERIC(8, 4) NOT NULL,
    max_drawdown NUMERIC(8, 4) NOT NULL,
    sharpe_ratio NUMERIC(8, 4),
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE backtest_results IS 'Historical backtesting comparison of ML rule-based strategy versus passive benchmark';
