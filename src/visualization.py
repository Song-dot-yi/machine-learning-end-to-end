"""Reusable plots saved by the project analysis pipeline."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(data, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=data, x="y", order=["no", "yes"], ax=ax)
    ax.set(title="Bank Marketing Target Distribution", xlabel="Subscription", ylabel="Customers")
    _save(fig, path)


def plot_feature_distributions(data, path):
    columns = [c for c in ["age", "balance", "day", "campaign", "pdays", "previous"] if c in data]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, column in zip(axes.flat, columns):
        sns.histplot(data=data, x=column, hue="y", stat="density", common_norm=False, element="step", ax=ax)
        ax.set_title(column)
    _save(fig, path)


def plot_correlation_matrix(data, path):
    numeric = data.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numerical Feature Correlation")
    _save(fig, path)


def plot_model_comparison(metrics, path):
    long = metrics.melt(id_vars="model", value_vars=["pr_auc", "f1", "recall"], var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=long, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    _save(fig, path)


def plot_threshold_metrics(results, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for column in ["precision", "recall", "f1"]:
        ax.plot(results["threshold"], results[column], label=column.upper())
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Threshold vs Classification Metrics")
    ax.legend()
    _save(fig, path)


def plot_threshold_profit(results, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(results["threshold"], results["profit"], color="darkred")
    ax.axvline(results.loc[results["profit"].idxmax(), "threshold"], color="black", linestyle="--")
    ax.set(xlabel="Decision threshold", ylabel="Simulated profit", title="Threshold vs Business Profit")
    _save(fig, path)


def plot_evaluation_curves(y_true, probabilities, path_prefix, title_prefix="Final model"):
    prefix = Path(path_prefix)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title(f"{title_prefix} ROC curve")
    _save(fig, prefix.with_name("roc_curve.png"))
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, probabilities, ax=ax)
    ax.set_title(f"{title_prefix} Precision–Recall curve")
    _save(fig, prefix.with_name("pr_curve.png"))


def plot_confusion(y_true, predictions, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, predictions, ax=ax, colorbar=False)
    ax.set_title("Final Test Confusion Matrix")
    _save(fig, path)


def plot_calibration(models, y_true, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, probabilities in models.items():
        CalibrationDisplay.from_predictions(y_true, probabilities, n_bins=10, strategy="quantile", name=name, ax=ax)
    ax.set_title("Probability Calibration")
    _save(fig, path)
