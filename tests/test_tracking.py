"""Tests for src/tracking/mlflow_utils.py — uses a temporary local tracking store."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

import mlflow

pytestmark = pytest.mark.integration

from src.tracking.mlflow_utils import (
    end_run,
    get_active_run_id,
    init_tracking,
    load_lightgbm_model,
    log_artifact,
    log_lightgbm_model,
    log_metrics,
    log_params,
    log_tags,
    start_run,
)


@pytest.fixture(scope="module")
def mlflow_env(tmp_path_factory):
    """Set up a temporary MLflow tracking directory for the entire test module."""
    tmp = tmp_path_factory.mktemp("mlflow_tests")
    tracking_uri = str(tmp / "mlruns")
    exp_id = init_tracking(tracking_uri, "test-experiment")
    return tracking_uri, exp_id, tmp


def test_init_creates_experiment(mlflow_env):
    _, exp_id, _ = mlflow_env
    assert exp_id is not None


def test_start_and_end_run(mlflow_env):
    with start_run(run_name="test_run_1"):
        run_id = get_active_run_id()
        assert run_id is not None
    assert mlflow.active_run() is None


def test_log_params(mlflow_env):
    with start_run(run_name="param_test"):
        log_params({"alpha": 0.01, "max_depth": 5})
        run_id = get_active_run_id()
    run = mlflow.get_run(run_id)
    assert run.data.params["alpha"] == "0.01"
    assert run.data.params["max_depth"] == "5"


def test_log_metrics(mlflow_env):
    with start_run(run_name="metric_test"):
        log_metrics({"roc_auc": 0.7614, "f1": 0.2721})
        run_id = get_active_run_id()
    run = mlflow.get_run(run_id)
    assert abs(run.data.metrics["roc_auc"] - 0.7614) < 1e-6
    assert abs(run.data.metrics["f1"] - 0.2721) < 1e-6


def test_log_tags(mlflow_env):
    with start_run(run_name="tag_test"):
        log_tags({"model_type": "lightgbm", "phase": "4"})
        run_id = get_active_run_id()
    run = mlflow.get_run(run_id)
    assert run.data.tags["model_type"] == "lightgbm"


def test_log_artifact(mlflow_env, tmp_path):
    artifact_file = tmp_path / "dummy.json"
    artifact_file.write_text('{"key": "value"}')
    with start_run(run_name="artifact_test"):
        log_artifact(str(artifact_file))
        run_id = get_active_run_id()
    client = mlflow.tracking.MlflowClient()
    artifacts = client.list_artifacts(run_id)
    names = [a.path for a in artifacts]
    assert "dummy.json" in names


def test_log_and_load_lightgbm_model(mlflow_env):
    X = np.random.default_rng(42).standard_normal((100, 5))
    y = (X[:, 0] > 0).astype(int)
    model = LGBMClassifier(n_estimators=5, verbose=-1, n_jobs=1)
    model.fit(X, y)

    with start_run(run_name="model_log_test"):
        sample = pd.DataFrame(X[:1], columns=[f"f{i}" for i in range(5)])
        log_lightgbm_model(model, artifact_path="test_model", input_example=sample)
        run_id = get_active_run_id()

    loaded = load_lightgbm_model(f"runs:/{run_id}/test_model")
    assert loaded.n_features_ == 5
    pred = loaded.predict_proba(X[:1])
    assert pred.shape == (1, 2)
    assert 0.0 <= pred[0, 1] <= 1.0
