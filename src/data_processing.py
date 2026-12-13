"""Data processing and feature engineering module for Credit Risk Evaluator.

Provides data loading, leakage-free train/test splitting, row-wise domain feature
engineering, and Scikit-Learn preprocessing pipeline construction.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_risk_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

NUMERICAL_FEATURES: List[str] = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "cred_hist_to_age_ratio",
    "debt_burden_index",
]

RAW_NUMERICAL_FEATURES: List[str] = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES: List[str] = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

TARGET_COLUMN: str = "loan_status"


def load_raw_data(file_path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load credit dataset from CSV file."""
    path = Path(file_path)
    logger.info("Loading raw dataset from %s", path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at path: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"File at {path} is empty.")
    logger.info("Successfully loaded %d rows and %d columns.", df.shape[0], df.shape[1])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply strictly row-wise domain feature engineering (zero cross-row leakage).

    Missing values in ``loan_int_rate`` are preserved as ``NaN`` so that
    ``SimpleImputer(strategy='median')`` inside the training Pipeline learns
    the imputation median strictly from training folds.
    """
    logger.info("Applying row-wise domain-specific feature engineering.")
    df_feat = df.copy()

    safe_income = np.where(df_feat["person_income"] <= 0, 1.0, df_feat["person_income"])
    df_feat["loan_percent_income"] = np.round(df_feat["loan_amnt"] / safe_income, 4)

    adult_years = np.maximum(df_feat["person_age"] - 18, 1)
    df_feat["cred_hist_to_age_ratio"] = np.clip(
        np.round(df_feat["cb_person_cred_hist_length"] / adult_years, 4),
        0.0,
        1.0,
    )

    # Preserve NaN when loan_int_rate is missing; Pipeline handles median imputation
    df_feat["debt_burden_index"] = np.round(
        (df_feat["loan_int_rate"] / 100.0) * df_feat["loan_percent_income"],
        4,
    )

    return df_feat


def create_preprocessor(impute_numeric: bool = True) -> ColumnTransformer:
    """Create Scikit-Learn ColumnTransformer pipeline.

    When ``impute_numeric=True``, uses ``SimpleImputer(strategy='median', add_indicator=True)``
    so linear and tree models receive both imputed medians and explicit missingness flags.
    When ``impute_numeric=False``, preserves native ``NaN`` for tree models (XGBoost/LightGBM)
    while still scaling non-missing values with ``RobustScaler``.
    """
    num_steps = (
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]
        if impute_numeric
        else [("scaler", RobustScaler())]
    )
    numerical_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract transformed feature names from a fitted ColumnTransformer."""
    output_features: List[str] = []
    for name, pipe, cols in preprocessor.transformers_:
        if name == "num":
            if "imputer" in pipe.named_steps:
                output_features.extend(pipe.named_steps["imputer"].get_feature_names_out(cols).tolist())
            else:
                output_features.extend(cols)
        elif name == "cat":
            encoder = pipe.named_steps["onehot"]
            output_features.extend(encoder.get_feature_names_out(cols).tolist())
    return output_features


def prepare_data(
    file_path: str | Path = RAW_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load raw data, split into stratified train/test, and apply row-wise features."""
    df_raw = load_raw_data(file_path)

    raw_feature_cols = [c for c in RAW_NUMERICAL_FEATURES + CATEGORICAL_FEATURES if c in df_raw.columns]
    X_raw = df_raw[raw_feature_cols]
    y = df_raw[TARGET_COLUMN]

    logger.info(
        "Splitting dataset into train (%.0f%%) and test (%.0f%%) before feature engineering.",
        (1 - test_size) * 100,
        test_size * 100,
    )
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X_train = engineer_features(X_train_raw)[feature_cols]
    X_test = engineer_features(X_test_raw)[feature_cols]

    logger.info("Train shape: %s, Test shape: %s", X_train.shape, X_test.shape)
    logger.info(
        "Target distribution - Train: %.2f%% positive, Test: %.2f%% positive",
        y_train.mean() * 100,
        y_test.mean() * 100,
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = prepare_data()
    prep = create_preprocessor()
    X_tr_proc = prep.fit_transform(X_tr)
    feat_names = get_feature_names(prep)
    print("Preprocessing test successful!")
    print(f"Processed shape: {X_tr_proc.shape}")
    print(f"Feature count: {len(feat_names)}")
