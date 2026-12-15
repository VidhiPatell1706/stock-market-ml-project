-- ====================================================================
-- Script 05: Production SQL Analysis Queries
-- Database: stock_market_db
-- Description: 13 Analytical SQL queries demonstrating aggregation,
-- window functions, joins, subqueries, and reporting metrics.
-- ====================================================================

-- 1. Get the latest recorded market price for a given stock symbol
SELECT 
    s.symbol,
    s.company_name,
    p.trade_date,
    p.open_price,
    p.high_price,
    p.low_price,
    p.close_price,
    p.volume
FROM stock_prices p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY p.trade_date DESC
LIMIT 1;

-- 2. Query historical price series for the last 30 trading days
SELECT 
    p.trade_date,
    p.open_price,
    p.high_price,
    p.low_price,
    p.close_price,
    p.volume
FROM stock_prices p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY p.trade_date DESC
LIMIT 30;

-- 3. Highest closing price on record with corresponding date
SELECT 
    s.symbol,
    p.trade_date AS all_time_high_date,
    p.close_price AS all_time_high_close
FROM stock_prices p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY p.close_price DESC
LIMIT 1;

-- 4. Lowest closing price on record with corresponding date
SELECT 
    s.symbol,
    p.trade_date AS all_time_low_date,
    p.close_price AS all_time_low_close
FROM stock_prices p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY p.close_price ASC
LIMIT 1;

-- 5. Annual average closing price and total volume trends
SELECT 
    s.symbol,
    EXTRACT(YEAR FROM p.trade_date) AS trading_year,
    COUNT(p.trade_date) AS total_trading_days,
    ROUND(AVG(p.close_price), 2) AS avg_annual_close,
    ROUND(MIN(p.close_price), 2) AS min_annual_close,
    ROUND(MAX(p.close_price), 2) AS max_annual_close,
    ROUND(AVG(p.volume), 0) AS avg_daily_volume
FROM stock_prices p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
GROUP BY s.symbol, EXTRACT(YEAR FROM p.trade_date)
ORDER BY trading_year DESC;

-- 6. Average trading volume across all registered stocks
SELECT 
    s.symbol,
    s.company_name,
    COUNT(p.trade_date) AS recorded_bars,
    ROUND(AVG(p.volume), 0) AS overall_avg_volume,
    MAX(p.volume) AS peak_volume
FROM stocks s
LEFT JOIN stock_prices p ON s.stock_id = p.stock_id
GROUP BY s.symbol, s.company_name
ORDER BY overall_avg_volume DESC NULLS LAST;

-- 7. Statistical distribution of daily returns
SELECT 
    s.symbol,
    COUNT(f.daily_return) AS total_return_observations,
    ROUND(AVG(f.daily_return) * 100, 4) AS mean_daily_return_pct,
    ROUND(STDDEV(f.daily_return) * 100, 4) AS daily_volatility_pct,
    ROUND(MIN(f.daily_return) * 100, 2) AS worst_single_day_pct,
    ROUND(MAX(f.daily_return) * 100, 2) AS best_single_day_pct
FROM stock_features f
JOIN stocks s ON f.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
GROUP BY s.symbol;

-- 8. Compare latest performance metrics across all trained ML models
SELECT 
    s.symbol,
    m.model_name,
    m.accuracy,
    m.precision_score,
    m.recall_score,
    m.f1_score,
    m.roc_auc,
    m.test_start_date,
    m.test_end_date,
    m.training_timestamp
FROM model_results m
JOIN stocks s ON m.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY m.f1_score DESC;

-- 9. Latest forward-looking direction prediction
SELECT 
    s.symbol,
    p.prediction_date,
    p.predicted_direction,
    ROUND(p.probability_up * 100, 2) AS probability_up_pct,
    p.model_name,
    p.created_at
FROM predictions p
JOIN stocks s ON p.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY p.prediction_date DESC, p.created_at DESC
LIMIT 1;

-- 10. Prediction audit log (last 15 generated predictions)
SELECT 
    s.symbol,
    p.prediction_date,
    p.predicted_direction,
    ROUND(p.probability_up * 100, 2) AS prob_up_pct,
    p.model_name,
    p.created_at
FROM predictions p
JOIN stocks s ON p.stock_id = s.stock_id
ORDER BY p.prediction_date DESC
LIMIT 15;

-- 11. Historical Backtesting Strategy vs Buy & Hold comparison
SELECT 
    s.symbol,
    b.model_name,
    ROUND(b.strategy_return * 100, 2) AS strategy_cumulative_return_pct,
    ROUND(b.buy_hold_return * 100, 2) AS buy_hold_cumulative_return_pct,
    ROUND(b.max_drawdown * 100, 2) AS max_drawdown_pct,
    ROUND(b.sharpe_ratio, 2) AS sharpe_ratio,
    b.start_date,
    b.end_date
FROM backtest_results b
JOIN stocks s ON b.stock_id = s.stock_id
WHERE s.symbol = 'RELIANCE.NS'
ORDER BY b.created_at DESC;

-- 12. Database health & total record counts across all tables
SELECT 
    'stocks' AS table_name, COUNT(*) AS total_rows FROM stocks
UNION ALL
SELECT 
    'stock_prices', COUNT(*) FROM stock_prices
UNION ALL
SELECT 
    'stock_features', COUNT(*) FROM stock_features
UNION ALL
SELECT 
    'model_results', COUNT(*) FROM model_results
UNION ALL
SELECT 
    'predictions', COUNT(*) FROM predictions
UNION ALL
SELECT 
    'backtest_results', COUNT(*) FROM backtest_results;

-- 13. Comprehensive stock-wise summary matrix
SELECT 
    s.stock_id,
    s.symbol,
    s.company_name,
    s.exchange,
    COUNT(DISTINCT p.trade_date) AS total_price_bars,
    MIN(p.trade_date) AS earliest_date,
    MAX(p.trade_date) AS latest_date,
    COUNT(DISTINCT f.trade_date) AS total_feature_bars,
    COUNT(DISTINCT pr.prediction_id) AS total_predictions_logged
FROM stocks s
LEFT JOIN stock_prices p ON s.stock_id = p.stock_id
LEFT JOIN stock_features f ON s.stock_id = f.stock_id
LEFT JOIN predictions pr ON s.stock_id = pr.stock_id
GROUP BY s.stock_id, s.symbol, s.company_name, s.exchange
ORDER BY s.stock_id;
