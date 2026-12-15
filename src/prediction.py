"""
Inference & Prediction Module for Stock Market ML Project.
----------------------------------------------------------
Generates forward-looking next-trading-day direction predictions (UP / DOWN)
using the trained classification pipeline and latest technical indicator values.
Persists predictions with probability scores to PostgreSQL.
"""

from typing import Dict, Any, Optional
from datetime import datetime, timedelta, date
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_TICKER, FEATURE_COLUMNS, MODEL_PATH, DEFAULT_COMPANY_NAME
)
from src.logger import logger
from src.feature_engineering import calculate_features, get_latest_inference_features
from src.model_training import load_saved_model
from src.database import get_or_create_stock, insert_prediction, test_connection


def predict_next_day(
    features_df: pd.DataFrame,
    model: Optional[Any] = None,
    model_name: str = "Trained Model",
    ticker: str = DEFAULT_TICKER,
    save_to_db: bool = True
) -> Dict[str, Any]:
    """
    Generates next-trading-day direction prediction for a stock using the latest available features.

    Parameters:
    -----------
    features_df : pd.DataFrame
        DataFrame with computed indicators.
    model : Any, optional
        Trained scikit-learn model/pipeline. If None, loads from MODEL_PATH.
    model_name : str
        Name of the model being used.
    ticker : str
        Stock symbol.
    save_to_db : bool
        Whether to record prediction into PostgreSQL.

    Returns:
    --------
    Dict[str, Any]
        Dictionary with prediction results, probabilities, dates, and disclaimer.
    """
    logger.info(f"Generating next-day direction prediction for {ticker}...")

    if model is None:
        model = load_saved_model(MODEL_PATH)

    # Extract the single latest feature row (today's close & indicator values)
    latest_feature_df = get_latest_inference_features(features_df)
    latest_date = latest_feature_df["trade_date"].iloc[0]
    if isinstance(latest_date, (pd.Timestamp, datetime, date)):
        latest_date_str = latest_date.strftime("%Y-%m-%d")
    else:
        latest_date_str = str(latest_date)

    # Next trading day approximation (adding 1 day or skipping weekend)
    dt_obj = pd.to_datetime(latest_date)
    next_day = dt_obj + timedelta(days=1)
    if next_day.weekday() == 5:  # Saturday -> Monday
        next_day += timedelta(days=2)
    elif next_day.weekday() == 6:  # Sunday -> Monday
        next_day += timedelta(days=1)
    next_trade_date_str = next_day.strftime("%Y-%m-%d")

    # Extract feature matrix X
    X_latest = latest_feature_df[FEATURE_COLUMNS]

    # Predict class (1 = UP, 0 = DOWN)
    prediction_class = int(model.predict(X_latest)[0])
    predicted_direction = "UP" if prediction_class == 1 else "DOWN"

    # Compute probability
    probability_up = 0.50
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_latest)[0]
        # In binary classification, class 1 is the second index
        if len(probs) >= 2:
            probability_up = float(probs[1])
        else:
            probability_up = float(probs[0])
    elif hasattr(model, "decision_function"):
        # For SVM without probability, use sigmoid approximation
        decision = model.decision_function(X_latest)[0]
        probability_up = float(1.0 / (1.0 + np.exp(-decision)))

    result = {
        "ticker": ticker,
        "latest_data_date": latest_date_str,
        "target_prediction_date": next_trade_date_str,
        "predicted_direction": predicted_direction,
        "prediction_class": prediction_class,
        "probability_up": float(probability_up),
        "probability_down": float(1.0 - probability_up),
        "model_name": model_name,
        "features_used": {col: float(latest_feature_df[col].iloc[0]) for col in FEATURE_COLUMNS},
        "disclaimer": (
            "Educational System: This prediction is generated from historical statistical patterns "
            "and does not constitute financial advice. Past performance is no guarantee of future market results."
        )
    }

    logger.info(
        f"Prediction Result for {ticker} on {next_trade_date_str}: "
        f"Direction={predicted_direction}, Probability(UP)={probability_up:.2%}"
    )

    # Optionally record prediction to PostgreSQL
    if save_to_db:
        try:
            if test_connection():
                stock_id = get_or_create_stock(symbol=ticker)
                insert_prediction(
                    stock_id=stock_id,
                    prediction_date=next_trade_date_str,
                    predicted_direction=predicted_direction,
                    probability_up=probability_up,
                    model_name=model_name
                )
        except Exception as e:
            logger.warning(f"Could not persist prediction to database: {e}")

    return result
