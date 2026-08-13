from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def get_column_lists(X: pd.DataFrame) -> tuple[list, list]:
    """Split columns into numerical and categorical lists.

    Uses ``include=["number", "bool"]`` so that bool-like columns
    (e.g. DAYS_EMPLOYED_ANOM) are never silently dropped.
    """
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(
    numerical_cols: list, categorical_cols: list
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer. Must be fitted on training data only.

    Numerical  : median imputation.
    Categorical: constant "Unknown" imputation → OneHotEncoder(handle_unknown="ignore").
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("numerical", num_pipeline, numerical_cols),
            ("categorical", cat_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def get_feature_names(
    preprocessor: ColumnTransformer,
    numerical_cols: list,
    categorical_cols: list,
) -> list:
    """Return column names matching the ColumnTransformer output array."""
    ohe_names = (
        preprocessor.named_transformers_["categorical"]["encoder"]
        .get_feature_names_out(categorical_cols)
        .tolist()
    )
    return list(numerical_cols) + ohe_names


def split_features_target(
    df: pd.DataFrame, target_col: str = "TARGET"
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X from target vector y."""
    return df.drop(columns=[target_col]), df[target_col].copy()


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def save_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: str,
) -> None:
    """Save raw (feature-engineered, pre-pipeline) train/test splits as CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(out / "X_train.csv", index=True)
    X_test.to_csv(out / "X_test.csv", index=True)
    y_train.to_csv(out / "y_train.csv", header=True)
    y_test.to_csv(out / "y_test.csv", header=True)


def save_preprocessor(preprocessor: ColumnTransformer, output_dir: str) -> None:
    """Persist the fitted preprocessor to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out / "preprocessor.joblib")


def load_preprocessor(output_dir: str) -> ColumnTransformer:
    """Load a previously fitted preprocessor from disk."""
    return joblib.load(Path(output_dir) / "preprocessor.joblib")
