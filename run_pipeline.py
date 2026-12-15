"""
Master End-to-End Execution Pipeline for Stock Market ML Analytics.
-------------------------------------------------------------------
Orchestrates the entire Data Science lifecycle:
1. Configuration loading & initialization
2. Data collection via Yahoo Finance (RELIANCE.NS)
3. Quality & financial constraint validation
4. Data cleaning & normalization
5. PostgreSQL schema connectivity & stock registration
6. Historical price ingestion (upsert)
7. Technical feature engineering & target generation
8. PostgreSQL feature storage
9. Chronological train/test splitting (Leakage prevention)
10. Multi-model training (Logistic Regression, Random Forest, SVM)
11. TimeSeriesSplit cross-validation & hyperparameter tuning
12. Out-of-sample model evaluation & database persistence
13. Best model serialization to disk (joblib)
14. Next-trading-day direction prediction
15. Historical strategy backtesting vs Buy & Hold benchmark
16. Final executive terminal reporting

Usage:
    python run_pipeline.py
"""

import sys
from datetime import datetime
import pandas as pd

from src.config import (
    DEFAULT_TICKER, DEFAULT_COMPANY_NAME, DEFAULT_EXCHANGE, DEFAULT_SECTOR,
    SUPPORTED_TICKERS, START_DATE, END_DATE, TEST_START_DATE, MODEL_PATH,
    MODEL_METRICS_PATH, TRANSACTION_COST
)
from src.logger import logger
from src.data_collection import fetch_stock_data
from src.data_validation import validate_raw_data
from src.data_cleaning import clean_stock_data
from src.feature_engineering import calculate_features, prepare_ml_dataset
from src.model_training import split_time_series_data, tune_and_train_models, save_best_model, extract_feature_importance
from src.model_evaluation import build_comparison_dataframe
from src.prediction import predict_next_day
from src.backtesting import run_backtest
from src.database import (
    test_connection, get_or_create_stock, insert_stock_prices,
    insert_features, insert_model_result, get_database_summary
)


def run_full_pipeline(ticker: str = DEFAULT_TICKER):
    """
    Executes the full automated Data Science pipeline.
    """
    print("\n" + "=" * 80)
    print("   STOCK MARKET ANALYTICS & ML DIRECTION PREDICTION SYSTEM")
    print("   Automated End-to-End Data Science & Machine Learning Pipeline")
    print("=" * 80)
    print(f"[*] Target Stock Ticker    : {ticker}")
    print(f"[*] Analysis Start Date    : {START_DATE}")
    print(f"[*] Test Evaluation Split  : {TEST_START_DATE}")
    print(f"[*] Execution Timestamp    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80 + "\n")

    # -------------------------------------------------------------
    # STEP 1 & 2: DATA COLLECTION
    # -------------------------------------------------------------
    print("[1/8] COLLECTING HISTORICAL MARKET DATA...")
    try:
        raw_df = fetch_stock_data(ticker=ticker, start_date=START_DATE, end_date=END_DATE, save_raw=True)
        print(f"      [+] Downloaded {len(raw_df)} raw daily price records from Yahoo Finance.")
    except Exception as e:
        logger.error(f"Pipeline failed at Data Collection step: {e}")
        print(f"      [!] ERROR: Failed to collect market data: {e}")
        sys.exit(1)

    # -------------------------------------------------------------
    # STEP 3: DATA VALIDATION
    # -------------------------------------------------------------
    print("\n[2/8] VALIDATING DATA INTEGRITY & FINANCIAL CONSTRAINTS...")
    is_valid, validation_errors = validate_raw_data(raw_df, strict=False)
    if is_valid:
        print("      [+] All OHLC and chronological validation checks PASSED.")
    else:
        print(f"      [!] Validation warnings identified ({len(validation_errors)}):")
        for err in validation_errors[:3]:
            print(f"          - {err}")

    # -------------------------------------------------------------
    # STEP 4: DATA CLEANING & NORMALIZATION
    # -------------------------------------------------------------
    print("\n[3/8] CLEANING & NORMALIZING DATA...")
    clean_df = clean_stock_data(raw_df, ticker=ticker, save_processed=True)
    print(f"      [+] Cleaned dataset prepared: {len(clean_df)} valid price bars.")

    # -------------------------------------------------------------
    # STEP 5 & 6: DATABASE INGESTION
    # -------------------------------------------------------------
    print("\n[4/8] CONNECTING TO POSTGRESQL DATABASE...")
    db_connected = test_connection()
    stock_id = None
    if db_connected:
        print("      [+] PostgreSQL connection established.")
        ticker_meta = SUPPORTED_TICKERS.get(ticker, {})
        stock_id = get_or_create_stock(
            symbol=ticker,
            company_name=ticker_meta.get("company_name", DEFAULT_COMPANY_NAME),
            exchange=ticker_meta.get("exchange", DEFAULT_EXCHANGE),
            sector=ticker_meta.get("sector", DEFAULT_SECTOR)
        )
        inserted_prices = insert_stock_prices(stock_id=stock_id, df=clean_df)
        print(f"      [+] Upserted {inserted_prices} daily price records into 'stock_prices' table.")
    else:
        print("      [!] PostgreSQL connection not active. (Proceeding with in-memory pipeline execution)")

    # -------------------------------------------------------------
    # STEP 7: FEATURE ENGINEERING
    # -------------------------------------------------------------
    print("\n[5/8] ENGINEERING TECHNICAL INDICATORS & TARGET LABEL...")
    features_df = calculate_features(clean_df)
    ml_df = prepare_ml_dataset(features_df)
    print(f"      [+] Computed: Daily Return, SMA (10, 20, 50), EMA (10, 20), Volatility (20d), RSI (14), Volume Change.")
    print(f"      [+] Generated Binary Direction Target (1=UP, 0=DOWN).")
    print(f"      [+] Complete observations ready for modeling: {len(ml_df)} rows.")

    if db_connected and stock_id is not None:
        inserted_feats = insert_features(stock_id=stock_id, df=features_df)
        print(f"      [+] Saved {inserted_feats} feature rows into 'stock_features' table.")

    # -------------------------------------------------------------
    # STEP 8: TIME-SERIES TRAIN / TEST SPLIT
    # -------------------------------------------------------------
    print("\n[6/8] EXECUTING CHRONOLOGICAL TRAIN/TEST SPLIT (LEAKAGE AUDIT)...")
    X_train, X_test, y_train, y_test, split_meta = split_time_series_data(ml_df, test_start_date=TEST_START_DATE)
    print(f"      [+] Training Set : {split_meta['train_start']} to {split_meta['train_end']} ({split_meta['train_rows']} samples)")
    print(f"      [+] Test Set     : {split_meta['test_start']} to {split_meta['test_end']} ({split_meta['test_rows']} samples)")
    print(f"      [+] Target Balance in Test Set: {split_meta['test_class_balance']}")

    # -------------------------------------------------------------
    # STEP 9: MODEL TRAINING & HYPERPARAMETER TUNING
    # -------------------------------------------------------------
    print("\n[7/8] TRAINING & TUNING CANDIDATE CLASSIFIERS (TimeSeriesSplit CV)...")
    trained_models, evaluations, best_model_name = tune_and_train_models(
        X_train, y_train, X_test, y_test, enable_tuning=True
    )

    comparison_df = build_comparison_dataframe(evaluations)
    print("\n--- OUT-OF-SAMPLE MODEL EVALUATION LEADERBOARD ---")
    print(comparison_df.to_string(index=False))

    # Save metrics to CSV
    comparison_df.to_csv(MODEL_METRICS_PATH, index=False)

    # Persist model results to DB
    if db_connected and stock_id is not None:
        for model_name, metrics in evaluations.items():
            insert_model_result(
                stock_id=stock_id,
                model_name=model_name,
                accuracy=metrics["accuracy"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                roc_auc=metrics["roc_auc"],
                train_start=split_meta["train_start"],
                train_end=split_meta["train_end"],
                test_start=split_meta["test_start"],
                test_end=split_meta["test_end"]
            )

    # Serialize Best Model
    best_model = trained_models[best_model_name]
    save_best_model(best_model, filepath=MODEL_PATH)
    print(f"\n      [+] Best Model Selected: '{best_model_name}'")
    print(f"      [+] Model artifact serialized to: {MODEL_PATH}")

    # Display Feature Importance if available
    feat_imp = extract_feature_importance(best_model)
    if not feat_imp.empty:
        print("\n--- Top Feature Importances ---")
        print(feat_imp.head(5).to_string(index=False))

    # -------------------------------------------------------------
    # STEP 10: PREDICTION & BACKTESTING
    # -------------------------------------------------------------
    print("\n[8/8] GENERATING PREDICTION & RUNNING HISTORICAL BACKTEST...")
    
    # 1. Forward-looking Prediction
    pred_result = predict_next_day(
        features_df=features_df,
        model=best_model,
        model_name=best_model_name,
        ticker=ticker,
        save_to_db=db_connected
    )
    print(f"\n--- NEXT TRADING DAY DIRECTION PREDICTION ---")
    print(f"Target Date       : {pred_result['target_prediction_date']}")
    print(f"Predicted Signal  : {pred_result['predicted_direction']} (Class: {pred_result['prediction_class']})")
    print(f"Confidence (UP)   : {pred_result['probability_up']:.2%}")
    print(f"Model Employed    : {pred_result['model_name']}")

    # 2. Historical Strategy Backtest
    test_slice = ml_df[ml_df["trade_date"] >= pd.to_datetime(TEST_START_DATE)].copy()
    backtest_summary, backtest_df = run_backtest(
        test_df=test_slice,
        model=best_model,
        model_name=best_model_name,
        ticker=ticker,
        transaction_cost=TRANSACTION_COST,
        save_to_db=db_connected
    )
    print(f"\n--- HISTORICAL BACKTEST PERFORMANCE SUMMARY ({backtest_summary['start_date']} to {backtest_summary['end_date']}) ---")
    print(f"ML Strategy Total Return  : {backtest_summary['strategy_return']:.2%}")
    print(f"Passive Buy & Hold Return : {backtest_summary['buy_hold_return']:.2%}")
    print(f"Strategy Maximum Drawdown : {backtest_summary['max_drawdown']:.2%}")
    print(f"Annualized Sharpe Ratio   : {backtest_summary['sharpe_ratio']:.2f}")
    print(f"Total Model Trades        : {backtest_summary['total_trades']}")
    print(f"Win Rate on Active Trades : {backtest_summary['win_rate_pct']:.1f}%")

    if db_connected:
        db_summary = get_database_summary()
        print("\n--- POSTGRESQL DATABASE RECORD SUMMARY ---")
        for table, count in db_summary.items():
            print(f"  * {table:18s}: {count:,} rows")

    print("\n" + "=" * 80)
    print("   PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("   Launch the Streamlit Dashboard using:")
    print("   streamlit run dashboard/app.py")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_full_pipeline()
