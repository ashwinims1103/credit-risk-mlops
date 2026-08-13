"""Unit tests for src/explainability/shap_explainer.py — uses small synthetic data."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.datasets import make_classification

from src.explainability.shap_explainer import (
    compute_shap_values,
    create_explainer,
    explain_applicant,
    feature_importance_df,
    sample_data,
)


@pytest.fixture(scope="module")
def lgbm_model_and_data():
    X, y = make_classification(n_samples=200, n_features=10, n_informative=6, random_state=42)
    feature_names = [f"feat_{i}" for i in range(10)]
    X_df = pd.DataFrame(X, columns=feature_names)
    model = LGBMClassifier(n_estimators=20, random_state=42, verbose=-1, n_jobs=1)
    model.fit(X[:160], y[:160])
    X_test_df = X_df.iloc[160:]
    y_test = pd.Series(y[160:], name="TARGET")
    return model, X_test_df, y_test, feature_names


def test_explainer_creates_without_error(lgbm_model_and_data):
    model, _, _, _ = lgbm_model_and_data
    explainer = create_explainer(model)
    assert explainer is not None


def test_shap_values_shape(lgbm_model_and_data):
    model, X_test_df, _, _ = lgbm_model_and_data
    explainer = create_explainer(model)
    sv = compute_shap_values(explainer, X_test_df)
    assert sv.shape == X_test_df.shape


def test_shap_values_no_nan_or_inf(lgbm_model_and_data):
    model, X_test_df, _, _ = lgbm_model_and_data
    explainer = create_explainer(model)
    sv = compute_shap_values(explainer, X_test_df)
    assert not np.isnan(sv).any()
    assert not np.isinf(sv).any()


def test_feature_importance_sorted(lgbm_model_and_data):
    model, X_test_df, _, feature_names = lgbm_model_and_data
    explainer = create_explainer(model)
    sv = compute_shap_values(explainer, X_test_df)
    df = feature_importance_df(sv, feature_names)
    assert df["mean_abs_shap"].is_monotonic_decreasing
    assert df["rank"].iloc[0] == 1


def test_feature_importance_has_all_features(lgbm_model_and_data):
    model, X_test_df, _, feature_names = lgbm_model_and_data
    explainer = create_explainer(model)
    sv = compute_shap_values(explainer, X_test_df)
    df = feature_importance_df(sv, feature_names)
    assert set(df["feature"]) == set(feature_names)


def test_local_explanation_structure(lgbm_model_and_data):
    model, X_test_df, _, feature_names = lgbm_model_and_data
    explainer = create_explainer(model)
    row = X_test_df.iloc[[0]]
    result = explain_applicant(model, explainer, row, feature_names, top_n=5)
    assert "default_probability" in result
    assert 0.0 <= result["default_probability"] <= 1.0
    assert result["risk_label"] in ("High Risk", "Low Risk")
    assert "top_risk_factors" in result
    assert "top_protective_factors" in result


def test_sample_data_deterministic():
    X = pd.DataFrame(np.random.default_rng(0).standard_normal((500, 3)), columns=["a", "b", "c"])
    s1 = sample_data(X, n=50, random_state=42)
    s2 = sample_data(X, n=50, random_state=42)
    pd.testing.assert_frame_equal(s1, s2)


def test_sample_data_returns_full_if_small():
    X = pd.DataFrame(np.ones((10, 2)), columns=["x", "y"])
    s = sample_data(X, n=100, random_state=42)
    assert len(s) == 10
