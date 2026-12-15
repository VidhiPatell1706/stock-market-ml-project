-- ====================================================================
-- Script 01: Create Database
-- Database: stock_market_db
-- Description: Creates the dedicated PostgreSQL database for market data,
-- features, model metrics, predictions, and backtests.
-- Note: In PostgreSQL/pgAdmin, connect to the default 'postgres' database
-- before executing this command, or right-click 'Databases' -> 'Create' -> 'Database'.
-- ====================================================================

CREATE DATABASE stock_market_db
    WITH 
    OWNER = postgres
    ENCODING = 'UTF8'
    CONNECTION LIMIT = -1;

COMMENT ON DATABASE stock_market_db
    IS 'Database for Stock Market ML Analytics and Direction Prediction System';
