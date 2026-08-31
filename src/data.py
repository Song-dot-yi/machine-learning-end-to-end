"""Data loading and dataset-splitting utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-additional-full.csv"
TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = ("duration",)


def load_data(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw UCI Bank Marketing data and remove duplicate rows.

    The target and leakage feature are deliberately retained here so that EDA can
    inspect the original schema.  Use :func:`get_features_and_target` for models.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download it and place it in data/raw/."
        )
    return pd.read_csv(path, sep=";").drop_duplicates().reset_index(drop=True)


def get_features_and_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and a binary target after dropping known leakage."""
    missing = {TARGET_COLUMN, *LEAKAGE_COLUMNS}.difference(data.columns)
    if missing:
        raise ValueError(f"Expected columns are missing: {sorted(missing)}")

    features = data.drop(columns=[TARGET_COLUMN, *LEAKAGE_COLUMNS]).copy()
    target = data[TARGET_COLUMN].map({"no": 0, "yes": 1})
    if target.isna().any():
        raise ValueError("Target column must contain only 'no' and 'yes'.")
    return features, target.astype(int)


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create reproducible stratified train/validation/test splits (70/15/15)."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between 0 and 1.")
    holdout_size = test_size + validation_size
    if holdout_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1.")

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features, target, test_size=holdout_size, stratify=target, random_state=random_state
    )
    validation_fraction = validation_size / holdout_size
    x_test, x_validation, y_test, y_validation = train_test_split(
        x_holdout,
        y_holdout,
        test_size=validation_fraction,
        stratify=y_holdout,
        random_state=random_state,
    )
    return x_train, x_validation, x_test, y_train, y_validation, y_test


def engineer_contact_features(features: pd.DataFrame) -> pd.DataFrame:
    """Represent ``pdays == -1`` as missing plus an explicit contact indicator."""
    result = features.copy()
    result["previously_contacted"] = (result["pdays"] != -1).astype(int)
    result.loc[result["pdays"] == -1, "pdays"] = np.nan
    return result
