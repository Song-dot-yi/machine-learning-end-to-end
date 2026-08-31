"""Reproduce the project's tables and figures from the raw dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix, average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from src.data import engineer_contact_features, get_features_and_target, load_data, split_data
from src.evaluation import evaluate_classification
from src.models import build_logistic_model, build_random_forest_model, build_xgboost_model
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor
from src.threshold import evaluate_thresholds, find_optimal_threshold
from src.visualization import plot_target_distribution

ROOT = Path(__file__).resolve().parent
FIGURES, METRICS, TABLES = ROOT / "results/figures", ROOT / "results/metrics", ROOT / "results/tables"
for folder in (FIGURES, METRICS, TABLES): folder.mkdir(parents=True, exist_ok=True)

# Import remaining plotting helpers without making the public module noisy.
from src.visualization import (plot_calibration, plot_confusion, plot_correlation_matrix, plot_evaluation_curves, plot_feature_distributions,
                               plot_model_comparison, plot_threshold_metrics, plot_threshold_profit)

data = load_data()
plot_target_distribution(data, FIGURES / "target_distribution.png")
plot_feature_distributions(data, FIGURES / "feature_distributions.png")
plot_correlation_matrix(data, FIGURES / "correlation_matrix.png")
X, y = get_features_and_target(data)
X = engineer_contact_features(X)
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

models = {
    "Logistic Regression": build_logistic_model(),
    "Decision Tree": Pipeline([("preprocess", build_preprocessor(scale_numeric=False)), ("model", DecisionTreeClassifier(max_depth=8, random_state=42))]),
    "Random Forest": build_random_forest_model(n_estimators=300, min_samples_leaf=5),
    "XGBoost": build_xgboost_model(n_estimators=250, max_depth=4, learning_rate=0.05),
}
probabilities = {}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    probabilities[name] = model.predict_proba(X_val)[:, 1]
    rows.append({"model": name, **evaluate_classification(y_val, probabilities[name])})
comparison = pd.DataFrame(rows)
comparison.to_csv(METRICS / "model_comparison.csv", index=False)
comparison.to_csv(METRICS / "baseline_results.csv", index=False)
plot_model_comparison(comparison, FIGURES / "model_comparison.png")

best_name = comparison.sort_values("pr_auc", ascending=False).iloc[0]["model"]
best_model = models[best_name]
val_prob = probabilities[best_name]
thresholds = evaluate_thresholds(y_val, val_prob)
thresholds.to_csv(METRICS / "threshold_results.csv", index=False)
plot_threshold_metrics(thresholds, FIGURES / "threshold_f1.png")
plot_threshold_profit(thresholds, FIGURES / "threshold_profit.png")
f1_choice = find_optimal_threshold(thresholds, "f1")
profit_choice = find_optimal_threshold(thresholds, "profit")

# Refit only after every model/threshold choice is frozen.
best_model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
test_prob = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= f1_choice["threshold"]).astype(int)
final_metrics = evaluate_classification(y_test, test_prob, f1_choice["threshold"])
final_metrics.update({"model": best_name, "f1_threshold": f1_choice["threshold"], "profit_threshold": profit_choice["threshold"],
                      "test_profit": evaluate_thresholds(y_test, test_prob, [f1_choice["threshold"]]).iloc[0]["profit"]})
pd.DataFrame([final_metrics]).to_csv(METRICS / "final_test_metrics.csv", index=False)
plot_confusion(y_test, test_pred, FIGURES / "confusion_matrix.png")
plot_evaluation_curves(y_test, test_prob, FIGURES / "evaluation")

calibration_models = {name: model.predict_proba(X_test)[:, 1] for name, model in models.items()}
plot_calibration(calibration_models, y_test, FIGURES / "calibration_curve.png")
calibration_rows = [{"model": name, "brier_score": brier_score_loss(y_test, prob), "roc_auc": roc_auc_score(y_test, prob), "pr_auc": average_precision_score(y_test, prob)} for name, prob in calibration_models.items()]
pd.DataFrame(calibration_rows).to_csv(METRICS / "calibration_results.csv", index=False)

# Feature importance and error slices for the selected model.
prep = best_model.named_steps["preprocess"]
estimator = best_model.named_steps["model"]
if hasattr(estimator, "feature_importances_"):
    pd.DataFrame({"feature": prep.get_feature_names_out(), "importance": estimator.feature_importances_}).sort_values("importance", ascending=False).to_csv(TABLES / "feature_importance.csv", index=False)

errors = X_test.copy()
errors["actual"] = y_test.to_numpy()
errors["probability"] = test_prob
errors["prediction"] = test_pred
errors["error_type"] = np.select([(errors.actual == 1) & (errors.prediction == 1), (errors.actual == 0) & (errors.prediction == 0), (errors.actual == 0) & (errors.prediction == 1), (errors.actual == 1) & (errors.prediction == 0)], ["TP", "TN", "FP", "FN"], default="other")
errors.to_csv(TABLES / "error_analysis.csv", index=False)

# Lightweight SHAP artifacts when the dependency is available.
try:
    import shap
    sample = X_test.sample(min(500, len(X_test)), random_state=42)
    transformed = prep.transform(sample)
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list): shap_values = shap_values[1]
    shap.summary_plot(shap_values, transformed, feature_names=prep.get_feature_names_out(), show=False, max_display=20)
    import matplotlib.pyplot as plt
    plt.savefig(FIGURES / "shap_summary.png", dpi=160, bbox_inches="tight"); plt.close()
    shap.summary_plot(shap_values, transformed, feature_names=prep.get_feature_names_out(), plot_type="bar", show=False, max_display=20)
    plt.savefig(FIGURES / "shap_beeswarm.png", dpi=160, bbox_inches="tight"); plt.close()
    for error_type in ("TP", "FP", "FN"):
        candidates = errors.index[errors["error_type"] == error_type]
        if len(candidates) == 0:
            continue
        row = errors.loc[[candidates[0]]]
        row_values = explainer.shap_values(prep.transform(row.drop(columns=["actual", "probability", "prediction", "error_type"])))
        if isinstance(row_values, list): row_values = row_values[1]
        expected = explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value
        explanation = shap.Explanation(values=row_values[0], base_values=expected, data=prep.transform(row.drop(columns=["actual", "probability", "prediction", "error_type"]))[0], feature_names=prep.get_feature_names_out())
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.savefig(FIGURES / f"shap_{error_type.lower()}.png", dpi=160, bbox_inches="tight"); plt.close()
except Exception as exc:
    (TABLES / "shap_note.txt").write_text(f"SHAP plots were not generated: {exc}\n", encoding="utf-8")

print(f"Completed analysis: best_model={best_name}, f1_threshold={f1_choice['threshold']:.2f}, profit_threshold={profit_choice['threshold']:.2f}")
print(pd.DataFrame([final_metrics]).to_string(index=False))
