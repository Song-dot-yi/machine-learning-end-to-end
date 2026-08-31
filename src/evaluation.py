"""Consistent classification metrics and diagnostic plots."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate_classification(y_true, probabilities, threshold: float = 0.5) -> dict[str, float]:
    """Calculate classification metrics using a declared probability threshold."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
    }


def metrics_frame(model_name: str, y_true, probabilities, threshold: float = 0.5) -> pd.DataFrame:
    """Return one model's metrics in a README/export-ready table."""
    return pd.DataFrame([{"model": model_name, **evaluate_classification(y_true, probabilities, threshold)}])


def plot_confusion_matrix(y_true, probabilities, threshold: float = 0.5, ax=None):
    predictions = (probabilities >= threshold).astype(int)
    return ConfusionMatrixDisplay.from_predictions(y_true, predictions, ax=ax, colorbar=False)


def plot_roc_curve(y_true, probabilities, ax=None):
    return RocCurveDisplay.from_predictions(y_true, probabilities, ax=ax)


def plot_pr_curve(y_true, probabilities, ax=None):
    return PrecisionRecallDisplay.from_predictions(y_true, probabilities, ax=ax)
