"""Tests for the FastAPI credit-risk prediction API."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app
from api.dependencies import get_prediction_service

client = TestClient(app)


@pytest.fixture(scope="module")
def sample_request():
    with open(Path(__file__).resolve().parent.parent / "api" / "examples" / "sample_request.json") as f:
        return json.load(f)


# ── health & info ────────────────────────────────────────────────────────────

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_info():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["model_features"] == 236
    assert "LightGBM" in body["model"]


# ── prediction ───────────────────────────────────────────────────────────────

def test_predict_valid(sample_request):
    r = client.post("/predict", json=sample_request)
    assert r.status_code == 200
    body = r.json()
    assert "prediction" in body
    assert "risk_probability" in body
    assert "risk_level" in body


def test_predict_probability_range(sample_request):
    r = client.post("/predict", json=sample_request)
    prob = r.json()["risk_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_risk_level_valid(sample_request):
    r = client.post("/predict", json=sample_request)
    assert r.json()["risk_level"] in ("LOW", "MEDIUM", "HIGH")


def test_predict_prediction_is_binary(sample_request):
    r = client.post("/predict", json=sample_request)
    assert r.json()["prediction"] in (0, 1)


def test_predict_minimal_request():
    """API should handle a request with only a few fields (rest default to None)."""
    minimal = {
        "AMT_INCOME_TOTAL": 100000,
        "AMT_CREDIT": 500000,
        "AMT_ANNUITY": 25000,
        "DAYS_BIRTH": -10000,
        "DAYS_EMPLOYED": -1000,
        "CNT_FAM_MEMBERS": 2,
    }
    r = client.post("/predict", json=minimal)
    assert r.status_code == 200
    assert 0.0 <= r.json()["risk_probability"] <= 1.0


def test_predict_invalid_request():
    """Completely wrong data should be rejected."""
    r = client.post("/predict", json={"DAYS_BIRTH": "not_a_number"})
    assert r.status_code == 422


# ── service-level checks ────────────────────────────────────────────────────

def test_service_feature_count():
    svc = get_prediction_service()
    assert svc.n_features == 236


def test_service_preprocessor_feature_count():
    svc = get_prediction_service()
    assert len(svc._feature_names) == 236
