"""
Model Evaluation Module for Stock Market ML Project.
----------------------------------------------------
Calculates classification metrics, confusion matrices, and ROC-AUC curves
for out-of-sample time-series evaluation.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.logger import logger


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Computes a comprehensive dictionary of classification performance metrics.

    Parameters:
    -----------
    y_true : np.ndarray
        True binary target values (0 or 1).
    y_pred : np.ndarray
        Predicted binary target values (0 or 1).
    y_prob : np.ndarray, optional
        Predicted probability of the positive class (1 = UP).
    model_name : str
        Descriptive algorithm name.

    Returns:
    --------
    Dict[str, Any]
        Dictionary containing accuracy, precision, recall, f1, roc_auc, and confusion_matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    roc_auc = None
    if y_prob is not None:
        try:
            # Handle 2D probability matrix or 1D positive class vector
            if y_prob.ndim == 2:
                prob_up = y_prob[:, 1]
            else:
                prob_up = y_prob
            roc_auc = roc_auc_score(y_true, prob_up)
        except Exception as e:
            logger.debug(f"Could not compute ROC-AUC for {model_name}: {e}")

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "model_name": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        },
        "raw_cm": cm
    }

    logger.info(
        f"Evaluation [{model_name}] -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | "
        f"Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc if roc_auc is not None else 'N/A'}"
    )

    return metrics


def build_comparison_dataframe(evaluations: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Formats multiple model evaluation dictionaries into a clean comparison DataFrame.
    """
    rows = []
    for name, res in evaluations.items():
        rows.append({
            "Model": name,
            "Accuracy": res["accuracy"],
            "Precision": res["precision"],
            "Recall": res["recall"],
            "F1-Score": res["f1"],
            "ROC-AUC": res["roc_auc"] if res["roc_auc"] is not None else np.nan
        })

    df_comp = pd.DataFrame(rows)
    # Sort by F1-Score descending
    df_comp = df_comp.sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    return df_comp
