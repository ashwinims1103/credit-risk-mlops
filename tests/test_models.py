"""Unit tests for src/models — use synthetic data only, no full dataset."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from src.models.train import train_model, save_model, load_model
from src.models.evaluate import evaluate_model, build_comparison_table
from src.models.predict import predict_proba, predict_binary


# ─── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def binary_dataset():
    """Small balanced synthetic dataset."""
    X, y_arr = make_classification(
        n_samples=400, n_features=10, n_informative=6,
        n_classes=2, random_state=42
    )
    y = pd.Series(y_arr, name="TARGET")
    return X, y


@pytest.fixture(scope="module")
def fitted_lr(binary_dataset):
    X, y = binary_dataset
    X_train, X_test = X[:320], X[320:]
    y_train, y_test = y[:320], y[320:]
    model = LogisticRegression(random_state=42, max_iter=300)
    model.fit(X_train, y_train)
    return model, X_test, y_test


# ─── train_model ─────────────────────────────────────────────────────────────

def test_train_model_returns_fitted_model_and_positive_time(binary_dataset):
    X, y = binary_dataset
    model = LogisticRegression(random_state=42, max_iter=100)
    fitted, elapsed = train_model(model, X, y)
    assert hasattr(fitted, "predict_proba")
    assert isinstance(elapsed, float) and elapsed > 0


def test_train_model_can_predict_after_training(binary_dataset):
    X, y = binary_dataset
    model = LogisticRegression(random_state=42, max_iter=100)
    fitted, _ = train_model(model, X, y)
    preds = fitted.predict(X)
    assert preds.shape == (len(X),)


# ─── predict utilities ────────────────────────────────────────────────────────

def test_predict_proba_range(fitted_lr):
    model, X_test, _ = fitted_lr
    probs = predict_proba(model, X_test)
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_predict_proba_shape(fitted_lr):
    model, X_test, _ = fitted_lr
    probs = predict_proba(model, X_test)
    assert probs.shape == (len(X_test),)


def test_predict_binary_only_zero_and_one(fitted_lr):
    model, X_test, _ = fitted_lr
    preds = predict_binary(model, X_test)
    assert set(preds).issubset({0, 1})


def test_predict_binary_threshold_zero_all_positive(fitted_lr):
    model, X_test, _ = fitted_lr
    preds = predict_binary(model, X_test, threshold=0.0)
    assert (preds == 1).all()


def test_predict_binary_threshold_one_all_negative(fitted_lr):
    model, X_test, _ = fitted_lr
    preds = predict_binary(model, X_test, threshold=1.0)
    assert (preds == 0).all()


# ─── evaluate_model ──────────────────────────────────────────────────────────

def test_evaluate_model_has_required_keys(fitted_lr):
    model, X_test, y_test = fitted_lr
    metrics = evaluate_model(model, X_test, y_test, "lr_test")
    required = {"model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "confusion_matrix"}
    assert required.issubset(metrics.keys())


def test_evaluate_model_metrics_in_valid_range(fitted_lr):
    model, X_test, y_test = fitted_lr
    metrics = evaluate_model(model, X_test, y_test, "lr_test")
    for key in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"):
        assert 0.0 <= metrics[key] <= 1.0, f"{key}={metrics[key]} out of [0,1]"


def test_evaluate_model_confusion_matrix_sums_to_total(fitted_lr):
    model, X_test, y_test = fitted_lr
    metrics = evaluate_model(model, X_test, y_test, "lr_test")
    cm = metrics["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(y_test)


def test_evaluate_model_records_name(fitted_lr):
    model, X_test, y_test = fitted_lr
    metrics = evaluate_model(model, X_test, y_test, "my_model_name")
    assert metrics["model"] == "my_model_name"


def test_evaluate_model_training_time_optional(fitted_lr):
    model, X_test, y_test = fitted_lr
    m_without = evaluate_model(model, X_test, y_test, "a")
    m_with    = evaluate_model(model, X_test, y_test, "a", training_time=3.14)
    assert "training_time_s" not in m_without
    assert m_with["training_time_s"] == 3.14


# ─── build_comparison_table ──────────────────────────────────────────────────

def test_comparison_table_columns(fitted_lr):
    model, X_test, y_test = fitted_lr
    m1 = evaluate_model(model, X_test, y_test, "model_a")
    m2 = evaluate_model(model, X_test, y_test, "model_b")
    df = build_comparison_table([m1, m2])
    assert list(df.columns) == ["model", "roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]


def test_comparison_table_sorted_by_roc_auc_descending(fitted_lr):
    model, X_test, y_test = fitted_lr
    strong = evaluate_model(model, X_test, y_test, "strong")
    weak   = {"model": "weak", "roc_auc": 0.50, "pr_auc": 0.10,
              "accuracy": 0.50, "precision": 0.50, "recall": 0.50, "f1": 0.50,
              "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0}}
    df = build_comparison_table([weak, strong])
    assert df.iloc[0]["roc_auc"] >= df.iloc[1]["roc_auc"]


def test_comparison_table_row_count(fitted_lr):
    model, X_test, y_test = fitted_lr
    metrics = [evaluate_model(model, X_test, y_test, f"m{i}") for i in range(3)]
    df = build_comparison_table(metrics)
    assert len(df) == 3


# ─── save / load roundtrip ────────────────────────────────────────────────────

def test_save_and_load_model_produces_identical_predictions(fitted_lr, tmp_path):
    model, X_test, _ = fitted_lr
    path = str(tmp_path / "lr.joblib")
    save_model(model, path)
    loaded = load_model(path)
    np.testing.assert_allclose(
        predict_proba(model, X_test),
        predict_proba(loaded, X_test),
    )


# ─── leakage guard ────────────────────────────────────────────────────────────

def test_target_not_in_feature_matrix_before_training(binary_dataset):
    X, y = binary_dataset
    # X is a numpy array here — no column names — but verify shape
    assert X.shape[1] == 10   # features only, no target column smuggled in
    assert y.name == "TARGET"
