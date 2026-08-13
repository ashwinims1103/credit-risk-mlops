"""SHAP explainability utilities for the tuned LightGBM model."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features.preprocessing import get_feature_names, load_preprocessor


# ─── loading helpers ────────────────────────────────────────────────────────

def load_model(path: str):
    return joblib.load(path)


def load_and_transform(splits_dir: str):
    """Load raw splits + fitted preprocessor, return transformed arrays with feature names."""
    d = Path(splits_dir)
    X_test_raw = pd.read_csv(d / "X_test.csv", index_col=0)
    y_test = pd.read_csv(d / "y_test.csv", index_col=0).squeeze("columns")
    preprocessor = load_preprocessor(splits_dir)

    num_cols = [c for c in preprocessor.transformers_[0][2]]
    cat_cols = [c for c in preprocessor.transformers_[1][2]]
    feature_names = get_feature_names(preprocessor, num_cols, cat_cols)

    X_test_t = preprocessor.transform(X_test_raw)
    X_test_df = pd.DataFrame(X_test_t, columns=feature_names, index=X_test_raw.index)
    return X_test_df, y_test, feature_names


# ─── SHAP computation ──────────────────────────────────────────────────────

def create_explainer(model):
    return shap.TreeExplainer(model)


def compute_shap_values(explainer, X_sample: pd.DataFrame) -> np.ndarray:
    """Return SHAP values array of shape (n_samples, n_features)."""
    sv = explainer.shap_values(X_sample)
    # TreeExplainer may return a list [class0, class1] for binary — take class 1
    if isinstance(sv, list):
        sv = sv[1]
    return sv


def sample_data(X: pd.DataFrame, n: int = 1000, random_state: int = 42) -> pd.DataFrame:
    if len(X) <= n:
        return X
    return X.sample(n=n, random_state=random_state)


# ─── global explanation ────────────────────────────────────────────────────

def feature_importance_df(shap_values: np.ndarray, feature_names: list) -> pd.DataFrame:
    """Build a sorted feature importance table from SHAP values."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_signed,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def save_summary_plot(shap_values: np.ndarray, X_sample: pd.DataFrame, path: str, max_display: int = 20):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


def save_bar_plot(shap_values: np.ndarray, X_sample: pd.DataFrame, path: str, max_display: int = 20):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", max_display=max_display, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


# ─── local explanation ──────────────────────────────────────────────────────

def explain_applicant(
    model, explainer, X_row: pd.DataFrame, feature_names: list, top_n: int = 10
) -> dict:
    """Generate a local explanation for a single applicant row."""
    proba = model.predict_proba(X_row)[:, 1][0]
    sv = compute_shap_values(explainer, X_row)[0]

    contributions = sorted(
        zip(feature_names, sv.tolist()),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    risk_factors = [(f, round(v, 4)) for f, v in contributions if v > 0][:top_n]
    protective_factors = [(f, round(v, 4)) for f, v in contributions if v < 0][:top_n]

    return {
        "default_probability": round(float(proba), 4),
        "risk_label": "High Risk" if proba >= 0.5 else "Low Risk",
        "top_risk_factors": [{"feature": f, "shap_contribution": v} for f, v in risk_factors],
        "top_protective_factors": [{"feature": f, "shap_contribution": v} for f, v in protective_factors],
    }


def save_local_plot(explainer, shap_values_row: np.ndarray, X_row: pd.DataFrame, path: str):
    """Save a SHAP waterfall plot for a single applicant."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]

    explanation = shap.Explanation(
        values=shap_values_row,
        base_values=base_value,
        data=X_row.values[0],
        feature_names=X_row.columns.tolist(),
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.waterfall(explanation, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


# ─── resume claim analysis ─────────────────────────────────────────────────

ENGINEERED_FEATURES = [
    "DAYS_EMPLOYED_ANOM", "AGE_YEARS", "EMPLOYED_YEARS",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON",
]


def analyze_engineered_feature_contribution(
    shap_values: np.ndarray, feature_names: list, y: pd.Series
) -> dict:
    """Quantify the contribution of engineered features to model predictions."""
    total_abs = np.abs(shap_values).sum(axis=1)  # per-sample total
    eng_indices = [i for i, f in enumerate(feature_names) if f in ENGINEERED_FEATURES]
    eng_abs = np.abs(shap_values[:, eng_indices]).sum(axis=1) if eng_indices else np.zeros(len(shap_values))

    # Overall proportion of SHAP importance from engineered features
    overall_pct = float(eng_abs.sum() / total_abs.sum()) * 100

    # Among actual defaulters only
    default_mask = y.values == 1
    if default_mask.any():
        default_pct = float(eng_abs[default_mask].sum() / total_abs[default_mask].sum()) * 100
    else:
        default_pct = 0.0

    # Fraction of defaulters for whom at least one engineered feature is in their top 5
    top5_count = 0
    n_defaults = int(default_mask.sum())
    for idx in np.where(default_mask)[0]:
        row_abs = np.abs(shap_values[idx])
        top5_feat_idx = np.argsort(row_abs)[-5:]
        top5_names = {feature_names[i] for i in top5_feat_idx}
        if top5_names & set(ENGINEERED_FEATURES):
            top5_count += 1
    top5_pct = (top5_count / n_defaults * 100) if n_defaults else 0.0

    return {
        "engineered_features": ENGINEERED_FEATURES,
        "engineered_feature_indices": eng_indices,
        "overall_shap_contribution_pct": round(overall_pct, 2),
        "default_shap_contribution_pct": round(default_pct, 2),
        "pct_defaults_with_eng_in_top5": round(top5_pct, 2),
        "n_defaults_in_sample": n_defaults,
    }
