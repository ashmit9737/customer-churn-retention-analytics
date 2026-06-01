from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMN, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def load_churn_data(path: Path) -> pd.DataFrame:
    """Load customer churn data from a CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run scripts/01_generate_dataset.py first."
        )
    return pd.read_csv(path)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model feature columns, excluding ID and target columns."""
    return [col for col in df.columns if col not in {ID_COLUMN, TARGET_COLUMN}]


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into feature matrix X and target vector y."""
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def infer_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Infer numerical and categorical feature columns."""
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing pipeline for numerical and categorical features."""
    numeric_features, categorical_features = infer_column_types(X)

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", encoder, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def train_test_split_churn(X: pd.DataFrame, y: pd.Series):
    """Create stratified train/test split for churn modeling."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return feature names after preprocessing."""
    feature_names: list[str] = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if name == "numeric":
            feature_names.extend(list(columns))
        elif name == "categorical":
            encoder = transformer
            encoded_names = encoder.get_feature_names_out(columns)
            feature_names.extend(encoded_names.tolist())
    return feature_names
