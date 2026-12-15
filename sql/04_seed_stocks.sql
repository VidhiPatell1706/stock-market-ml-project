-- ====================================================================
-- Script 04: Seed Stock Universe
-- Database: stock_market_db
-- Description: Seeds the master stock directory with prominent National
-- Stock Exchange (NSE) India benchmark equities.
-- ====================================================================

INSERT INTO stocks (symbol, company_name, exchange, sector)
VALUES 
    ('RELIANCE.NS', 'Reliance Industries Ltd', 'NSE', 'Energy & Retail'),
    ('TCS.NS', 'Tata Consultancy Services Ltd', 'NSE', 'Information Technology'),
    ('INFY.NS', 'Infosys Ltd', 'NSE', 'Information Technology'),
    ('HDFCBANK.NS', 'HDFC Bank Ltd', 'NSE', 'Banking & Financial Services'),
    ('ICICIBANK.NS', 'ICICI Bank Ltd', 'NSE', 'Banking & Financial Services'),
    ('ITC.NS', 'ITC Ltd', 'NSE', 'Consumer Goods & Conglomerate')
ON CONFLICT (symbol) DO UPDATE 
SET company_name = EXCLUDED.company_name,
    exchange = EXCLUDED.exchange,
    sector = EXCLUDED.sector;
