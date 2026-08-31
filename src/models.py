"""Model factory functions with explicit, reproducible defaults."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .preprocessing import build_preprocessor


def build_dummy_model() -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))])


def build_logistic_model(*, class_weight: str | None = None, c: float = 1.0) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(C=c, class_weight=class_weight, max_iter=2_000, random_state=42)),
    ])


def build_random_forest_model(**overrides: object) -> Pipeline:
    """Build the selected Random Forest; tuning choices came from 5-fold PR-AUC CV."""
    parameters = {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 10,
                  "max_features": "sqrt", "random_state": 42, "n_jobs": -1}
    parameters.update(overrides)
    return Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                     ("model", RandomForestClassifier(**parameters))])


def build_xgboost_model(**overrides: object) -> Pipeline:
    """Build an XGBoost baseline; pass CV-selected parameters through ``overrides``."""
    parameters = {"random_state": 42, "eval_metric": "logloss", "n_jobs": -1}
    parameters.update(overrides)
    return Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                     ("model", XGBClassifier(**parameters))])
