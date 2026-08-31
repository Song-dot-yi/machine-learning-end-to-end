"""Threshold and cost-sensitive decision analysis."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def calculate_profit(y_true, y_pred, reward_tp=100, cost_fp=5, cost_fn=100, reward_tn=0):
    """Calculate total profit for an explicit business cost scenario."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = reward_tp * tp - cost_fp * fp - cost_fn * fn + reward_tn * tn
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "profit": total}


def evaluate_thresholds(y_true, probabilities, thresholds=None, reward_tp=100, cost_fp=5, cost_fn=100):
    """Return precision/recall/F1 and business profit across thresholds."""
    thresholds = np.arange(0.05, 0.96, 0.01) if thresholds is None else thresholds
    rows = []
    for threshold in thresholds:
        predictions = (np.asarray(probabilities) >= threshold).astype(int)
        profit = calculate_profit(y_true, predictions, reward_tp, cost_fp, cost_fn)
        rows.append({
            "threshold": float(threshold),
            "precision": precision_score(y_true, predictions, zero_division=0),
            "recall": recall_score(y_true, predictions, zero_division=0),
            "f1": f1_score(y_true, predictions, zero_division=0),
            **profit,
        })
    return pd.DataFrame(rows)


def find_optimal_threshold(results, objective="f1"):
    """Select the threshold that maximises ``objective``."""
    if objective not in results.columns:
        raise ValueError(f"Unknown threshold objective: {objective}")
    return results.loc[results[objective].idxmax()].to_dict()
