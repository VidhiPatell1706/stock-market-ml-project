-- ====================================================================
-- Script 03: Create Database Indexes
-- Database: stock_market_db
-- Description: Creates B-tree indexes to optimize time-series queries,
-- table joins, date filtering, and prediction retrievals.
-- ====================================================================

-- 1. Accelerates stock symbol lookups during data ingestion
CREATE INDEX IF NOT EXISTS idx_stocks_symbol 
    ON stocks(symbol);

-- 2. Accelerates historical price time-series window queries (e.g. date range slicing)
CREATE INDEX IF NOT EXISTS idx_stock_prices_stock_date 
    ON stock_prices(stock_id, trade_date DESC);

-- 3. Accelerates feature matrix retrieval for ML training & inference
CREATE INDEX IF NOT EXISTS idx_stock_features_stock_date 
    ON stock_features(stock_id, trade_date DESC);

-- 4. Optimizes model result history lookup by stock and timestamp
CREATE INDEX IF NOT EXISTS idx_model_results_stock_date 
    ON model_results(stock_id, training_timestamp DESC);

-- 5. Speeds up latest prediction lookups on dashboard launch
CREATE INDEX IF NOT EXISTS idx_predictions_stock_date 
    ON predictions(stock_id, prediction_date DESC);

-- 6. Accelerates backtest result reporting
CREATE INDEX IF NOT EXISTS idx_backtest_stock_date 
    ON backtest_results(stock_id, created_at DESC);
