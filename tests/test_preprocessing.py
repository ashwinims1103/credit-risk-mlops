import numpy as np
import pandas as pd
import pytest

from src.features.preprocessing import (
    build_preprocessor,
    get_column_lists,
    get_feature_names,
    make_train_test_split,
    split_features_target,
)
from src.features.feature_engineering import add_engineered_features


@pytest.fixture
def sample_df():
    """Synthetic DataFrame with mixed types, missing values, and class imbalance."""
    rng = np.random.default_rng(42)
    n = 20
    return pd.DataFrame({
        "TARGET": [0] * 16 + [1] * 4,
        "num_a": rng.standard_normal(n).tolist(),
        "num_b": [None if i % 5 == 0 else float(i) for i in range(n)],
        "cat_a": ["low", "mid", "high", None] * 5,
        "cat_b": ["X", "Y", "Z", "X", "Y"] * 4,
    })


# --- split_features_target ---

def test_target_not_in_X(sample_df):
    X, _ = split_features_target(sample_df)
    assert "TARGET" not in X.columns


def test_y_is_target_column(sample_df):
    _, y = split_features_target(sample_df)
    assert y.name == "TARGET"


def test_split_preserves_row_count(sample_df):
    X, y = split_features_target(sample_df)
    assert len(X) == len(sample_df)
    assert len(y) == len(sample_df)


# --- make_train_test_split ---

def test_train_test_no_overlap(sample_df):
    X, y = split_features_target(sample_df)
    X_train, X_test, _, _ = make_train_test_split(X, y, test_size=0.3, random_state=42)
    assert len(set(X_train.index) & set(X_test.index)) == 0


def test_train_test_covers_all_rows(sample_df):
    X, y = split_features_target(sample_df)
    X_train, X_test, _, _ = make_train_test_split(X, y, test_size=0.3, random_state=42)
    assert len(X_train) + len(X_test) == len(X)


def test_stratification_preserves_distribution(sample_df):
    X, y = split_features_target(sample_df)
    _, _, y_train, y_test = make_train_test_split(X, y, test_size=0.3, random_state=42)
    full_mean = y.mean()
    assert abs(y_train.mean() - full_mean) < 0.15
    assert abs(y_test.mean() - full_mean) < 0.15


# --- build_preprocessor ---

def _get_fitted_preprocessor(sample_df):
    X, y = split_features_target(sample_df)
    X_train, X_test, _, _ = make_train_test_split(X, y, test_size=0.3, random_state=42)
    num_cols, cat_cols = get_column_lists(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)
    return preprocessor, X_test, num_cols, cat_cols


def test_preprocessor_no_missing_values(sample_df):
    preprocessor, X_test, _, _ = _get_fitted_preprocessor(sample_df)
    result = preprocessor.transform(X_test)
    assert not np.isnan(result).any()


def test_preprocessor_handles_unseen_categories(sample_df):
    preprocessor, X_test, _, cat_cols = _get_fitted_preprocessor(sample_df)
    X_unseen = X_test.copy()
    if cat_cols:
        X_unseen[cat_cols[0]] = "TOTALLY_NEW_VALUE"
    result = preprocessor.transform(X_unseen)
    # handle_unknown="ignore" → unseen category columns are all zeros, no error
    assert result is not None
    assert not np.isnan(result).any()


def test_get_feature_names_matches_output_width(sample_df):
    preprocessor, X_test, num_cols, cat_cols = _get_fitted_preprocessor(sample_df)
    names = get_feature_names(preprocessor, num_cols, cat_cols)
    output = preprocessor.transform(X_test)
    assert len(names) == output.shape[1]


def test_numerical_imputation_fills_nan(sample_df):
    """NaN values in numerical columns must be gone after transform."""
    preprocessor, X_test, _, _ = _get_fitted_preprocessor(sample_df)
    result = preprocessor.transform(X_test)
    assert not np.isnan(result).any()


# --- engineered features regression tests ---

def _make_engineered_df():
    """Minimal DataFrame that exercises all six engineered features."""
    return pd.DataFrame({
        "TARGET": [0, 1, 0, 1, 0, 0, 0, 1],
        "DAYS_BIRTH": [-10950, -15330, -20075, -12775, -18250, -14600, -11000, -16000],
        "DAYS_EMPLOYED": [365243, -1095, -2190, 365243, -730, -3650, -500, -1460],
        "AMT_CREDIT": [1e5, 2e5, 3e5, 1.5e5, 2.5e5, 1e5, 2e5, 3e5],
        "AMT_INCOME_TOTAL": [5e4, 6e4, 7.5e4, 4.5e4, 8e4, 5e4, 6e4, 7e4],
        "AMT_ANNUITY": [5000, 6000, 7500, 4500, 8000, 5000, 6000, 7000],
        "CNT_FAM_MEMBERS": [2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0, 1.0],
        "NAME_CONTRACT_TYPE": ["Cash", "Rev", "Cash", "Cash", "Rev", "Cash", "Rev", "Cash"],
    })


def test_all_engineered_features_in_column_lists():
    df = _make_engineered_df()
    df = add_engineered_features(df)
    X, _ = split_features_target(df)
    num_cols, cat_cols = get_column_lists(X)
    all_cols = set(num_cols) | set(cat_cols)
    expected = {"DAYS_EMPLOYED_ANOM", "AGE_YEARS", "EMPLOYED_YEARS",
                "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON"}
    missing = expected - all_cols
    assert not missing, f"Engineered features missing from column lists: {missing}"


def test_all_engineered_features_survive_preprocessing():
    df = _make_engineered_df()
    df = add_engineered_features(df)
    X, y = split_features_target(df)
    X_train, X_test, _, _ = make_train_test_split(X, y, test_size=0.25, random_state=42)
    num_cols, cat_cols = get_column_lists(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)
    feature_names = get_feature_names(preprocessor, num_cols, cat_cols)
    expected = {"DAYS_EMPLOYED_ANOM", "AGE_YEARS", "EMPLOYED_YEARS",
                "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON"}
    missing = expected - set(feature_names)
    assert not missing, f"Engineered features missing after transform: {missing}"


def test_get_column_lists_includes_bool_as_number():
    """bool columns must be classified as numerical, not silently dropped."""
    df = pd.DataFrame({"flag": [True, False, True], "val": [1.0, 2.0, 3.0]})
    num_cols, cat_cols = get_column_lists(df)
    assert "flag" in num_cols
