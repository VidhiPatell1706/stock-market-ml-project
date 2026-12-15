"""
Model Training Module for Stock Market ML Project.
--------------------------------------------------
Implements strict time-series-safe machine learning:
1. Chronological Train/Test Splitting (No random shuffling)
2. Scikit-learn Pipelines (Prevents scaling data leakage)
3. TimeSeriesSplit Cross-Validation for hyperparameter tuning
4. Multi-model training:
   - Logistic Regression
   - Support Vector Machine (SVC)
   - Random Forest Classifier
   - HistGradientBoosting Classifier
5. Comprehensive out-of-sample evaluation
6. Best model selection and serialization using Joblib
"""

from typing import Dict, Any, Tuple, Optional
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

from src.config import (
    FEATURE_COLUMNS, TARGET_COLUMN, TEST_START_DATE,
    MODEL_PATH, MODEL_METRICS_PATH, PARAM_GRIDS, CV_SPLITS, RANDOM_STATE
)
from src.logger import logger
from src.model_evaluation import evaluate_classifier, build_comparison_dataframe


def split_time_series_data(
    df: pd.DataFrame,
    test_start_date: str = TEST_START_DATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
    """
    Splits feature matrix chronologically into training and test sets.

    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned feature dataset containing trade_date, FEATURE_COLUMNS, and TARGET_COLUMN.
    test_start_date : str
        Cutoff date (YYYY-MM-DD). Data before is Train; data on/after is Test.

    Returns:
    --------
    X_train, X_test, y_train, y_test, split_metadata
    """
    logger.info(f"Performing chronological data split using cutoff date: {test_start_date}...")

    # Ensure strictly sorted by trade_date
    df = df.sort_values(by="trade_date", ascending=True).reset_index(drop=True)

    cutoff_ts = pd.to_datetime(test_start_date)
    train_mask = df["trade_date"] < cutoff_ts
    test_mask = df["trade_date"] >= cutoff_ts

    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split produced empty train ({len(train_df)}) or test ({len(test_df)}) set. "
            f"Verify that TEST_START_DATE ({test_start_date}) falls within the dataset date range."
        )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(int)

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(int)

    split_meta = {
        "train_start": train_df["trade_date"].min().strftime("%Y-%m-%d"),
        "train_end": train_df["trade_date"].max().strftime("%Y-%m-%d"),
        "train_rows": len(train_df),
        "test_start": test_df["trade_date"].min().strftime("%Y-%m-%d"),
        "test_end": test_df["trade_date"].max().strftime("%Y-%m-%d"),
        "test_rows": len(test_df),
        "train_class_balance": y_train.value_counts(normalize=True).to_dict(),
        "test_class_balance": y_test.value_counts(normalize=True).to_dict()
    }

    logger.info(
        f"Split Summary -> Train: {split_meta['train_start']} to {split_meta['train_end']} ({split_meta['train_rows']} rows) | "
        f"Test: {split_meta['test_start']} to {split_meta['test_end']} ({split_meta['test_rows']} rows)"
    )

    return X_train, X_test, y_train, y_test, split_meta


def get_model_pipelines() -> Dict[str, Any]:
    """
    Instantiates candidate classification models inside scikit-learn Pipelines.
    Pipelines ensure data transformations (like StandardScaler) are fitted strictly
    on training splits, eliminating data leakage.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(probability=True, random_state=RANDOM_STATE))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=4,
            random_state=RANDOM_STATE
        )
    }


def tune_and_train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    enable_tuning: bool = True
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], str]:
    """
    Trains candidate models using TimeSeriesSplit cross-validation and evaluates on the test set.

    Parameters:
    -----------
    X_train, y_train : Features and target for training
    X_test, y_test : Features and target for unseen chronological test evaluation
    enable_tuning : bool
        If True, performs GridSearchCV with TimeSeriesSplit over hyperparameter grids.

    Returns:
    --------
    Tuple[trained_models_dict, evaluations_dict, best_model_name]
    """
    models = get_model_pipelines()
    trained_models = {}
    evaluations = {}

    # TimeSeriesSplit ensures validation folds always occur strictly after training folds
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)

    for name, model in models.items():
        logger.info(f"Training and evaluating '{name}'...")

        if enable_tuning and name in PARAM_GRIDS:
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=PARAM_GRIDS[name],
                cv=tscv,
                scoring="f1",
                n_jobs=-1,
                refit=True
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            logger.info(f"[{name}] Best Hyperparameters: {grid_search.best_params_}")
        else:
            model.fit(X_train, y_train)
            best_model = model

        trained_models[name] = best_model

        # Generate Out-Of-Sample Predictions on Unseen Test Set
        y_pred = best_model.predict(X_test)
        y_prob = None
        if hasattr(best_model, "predict_proba"):
            y_prob = best_model.predict_proba(X_test)

        eval_result = evaluate_classifier(
            y_true=y_test.values,
            y_pred=y_pred,
            y_prob=y_prob,
            model_name=name
        )
        evaluations[name] = eval_result

    # Select best model based on F1-Score on test set (or Accuracy if tied)
    best_model_name = max(evaluations, key=lambda k: (evaluations[k]["f1"], evaluations[k]["accuracy"]))
    logger.info(f"Model Selection Completed. Selected Best Model: '{best_model_name}'")

    return trained_models, evaluations, best_model_name


def extract_feature_importance(model: Any, feature_names: list = FEATURE_COLUMNS) -> pd.DataFrame:
    """
    Extracts Gini feature importance from tree-based estimators (e.g. Random Forest).
    """
    # If model is inside a Pipeline
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("classifier", model)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        df_imp = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
        return df_imp
    return pd.DataFrame()


def save_best_model(model: Any, filepath: Path = MODEL_PATH) -> None:
    """
    Serializes the trained scikit-learn model/pipeline to disk using joblib.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Serialized best model artifact to: {filepath}")


def load_saved_model(filepath: Path = MODEL_PATH) -> Any:
    """
    Deserializes a saved model artifact from disk.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Trained model artifact not found at {filepath}. Run model training first.")
    return joblib.load(filepath)
