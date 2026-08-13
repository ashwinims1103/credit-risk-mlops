"""
Phase 6 — Record all existing experiment results into MLflow.

This script does NOT retrain any models.  It reads the metric JSONs and
model artifacts already on disk and logs them as MLflow runs so every
experiment is visible in the MLflow UI.

Run from the project root:
    python scripts/track_experiments.py
"""
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lightgbm
import mlflow
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.tracking.mlflow_utils import (
    end_run,
    get_active_run_id,
    init_tracking,
    log_artifact,
    log_lightgbm_model,
    log_metrics,
    log_params,
    log_tags,
    start_run,
)


def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def main():
    wall_start = time.perf_counter()

    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    METRICS_DIR = ROOT / config["reports"]["metrics_dir"]
    FIGURES_DIR = ROOT / config["reports"]["figures_dir"]
    MODELS_DIR  = ROOT / config["models"]["baseline_dir"]
    TUNED_DIR   = ROOT / config["models"]["tuned_dir"]
    TRACKING_URI = str(ROOT / config.get("mlflow", {}).get("tracking_uri", "mlruns"))
    EXPERIMENT   = config.get("mlflow", {}).get("experiment_name", "credit-risk")

    exp_id = init_tracking(TRACKING_URI, EXPERIMENT)
    print(f"MLflow tracking URI : {TRACKING_URI}")
    print(f"Experiment          : {EXPERIMENT}  (id={exp_id})")

    # ── shared environment tags ──────────────────────────────────────────────
    env_tags = {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "mlflow_version": mlflow.__version__,
        "dataset": "home_credit_default_risk",
        "random_state": "42",
        "test_size": "0.2",
        "n_train_rows": "246008",
        "n_test_rows": "61503",
        "n_raw_features": "110",
        "n_transformed_features": "236",
        "preprocessing_version": "get_column_lists_v2",
    }

    # ── 1. Log the 8 baseline models ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print("LOGGING BASELINE RUNS")
    print(f"{'='*60}")

    baseline_names = [
        "logistic_regression", "logistic_regression_balanced",
        "random_forest", "random_forest_balanced",
        "xgboost", "xgboost_balanced",
        "lightgbm", "lightgbm_balanced",
    ]

    for name in baseline_names:
        metrics_path = METRICS_DIR / f"{name}_metrics.json"
        if not metrics_path.exists():
            print(f"  SKIP {name}: no metrics file")
            continue

        m = _read_json(metrics_path)

        # Derive model family from name
        family = name.replace("_balanced", "")
        is_balanced = "balanced" in name

        tags = {
            **env_tags,
            "model_type": family,
            "model_variant": "balanced" if is_balanced else "default",
            "experiment_type": "baseline",
            "phase": "3" if "logistic" in name else "4",
        }

        with start_run(run_name=name, tags=tags):
            log_params({"model_name": name, "class_weight": "balanced" if is_balanced else "none"})
            log_metrics({
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "training_time_s": m.get("training_time_s", 0),
            })
            log_artifact(str(metrics_path))
            cm_path = FIGURES_DIR / f"cm_{name}.png"
            log_artifact(str(cm_path))
            run_id = get_active_run_id()
            print(f"  {name:<35} ROC-AUC={m['roc_auc']}  run={run_id}")

    # ── 2. Log the final tuned LightGBM model ───────────────────────────────
    print(f"\n{'='*60}")
    print("LOGGING FINAL TUNED MODEL")
    print(f"{'='*60}")

    final_metrics = _read_json(METRICS_DIR / "final_model_metrics.json")

    tags = {
        **env_tags,
        "model_type": "lightgbm",
        "model_variant": "balanced",
        "experiment_type": "tuned",
        "phase": "4.2",
    }

    with start_run(run_name="lightgbm_balanced_tuned", tags=tags):
        # Parameters
        best_params = final_metrics.get("best_params", {
            "n_estimators": 200, "num_leaves": 31, "max_depth": 7,
            "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.6,
            "reg_alpha": 0, "reg_lambda": 0, "min_child_samples": 20,
        })
        log_params({f"lgbm_{k}": v for k, v in best_params.items()})
        log_params({
            "model_name": "lightgbm_balanced_tuned",
            "class_weight": "balanced",
            "n_train_rows": 246008,
            "n_test_rows": 61503,
            "n_transformed_features": 236,
        })

        # Metrics
        log_metrics({
            "roc_auc": final_metrics["roc_auc"],
            "pr_auc": final_metrics["pr_auc"],
            "accuracy": final_metrics["accuracy"],
            "precision": final_metrics["precision"],
            "recall": final_metrics["recall"],
            "f1": final_metrics["f1"],
            "training_time_s": final_metrics.get("training_time_s", 0),
        })

        # Artifacts
        for artifact in [
            METRICS_DIR / "final_model_metrics.json",
            METRICS_DIR / "model_comparison.csv",
            METRICS_DIR / "shap_feature_importance.csv",
            METRICS_DIR / "engineered_features_analysis.json",
            FIGURES_DIR / "cm_lightgbm_balanced_tuned.png",
            FIGURES_DIR / "roc_lightgbm_balanced_tuned.png",
            FIGURES_DIR / "pr_lightgbm_balanced_tuned.png",
            FIGURES_DIR / "roc_comparison.png",
            FIGURES_DIR / "pr_comparison.png",
            FIGURES_DIR / "shap_summary.png",
            FIGURES_DIR / "shap_bar.png",
            ROOT / "reports" / "explainability_report.md",
        ]:
            log_artifact(str(artifact))

        # Log the LightGBM model via the native MLflow flavor
        import joblib
        model = joblib.load(str(TUNED_DIR / "lightgbm_balanced_tuned.joblib"))
        sample_input = pd.DataFrame(
            np.zeros((1, 236)),
            columns=[f"f{i}" for i in range(236)],
        )
        log_lightgbm_model(model, artifact_path="model", input_example=sample_input)

        final_run_id = get_active_run_id()
        print(f"  Run ID   : {final_run_id}")
        print(f"  ROC-AUC  : {final_metrics['roc_auc']}")
        print(f"  PR-AUC   : {final_metrics['pr_auc']}")
        print(f"  Model URI: runs:/{final_run_id}/model")

    # ── 3. Verify model reload ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("MODEL RELOAD VERIFICATION")
    print(f"{'='*60}")

    model_uri = f"runs:/{final_run_id}/model"
    loaded = mlflow.lightgbm.load_model(model_uri)
    print(f"  Loaded from: {model_uri}")
    print(f"  n_features_: {loaded.n_features_}")
    assert loaded.n_features_ == 236, f"Expected 236, got {loaded.n_features_}"

    dummy = np.zeros((1, 236))
    pred = loaded.predict_proba(dummy)
    print(f"  Prediction shape: {pred.shape}")
    assert pred.shape == (1, 2)
    print("  Model reload and prediction OK")

    print(f"\nTotal wall time: {round(time.perf_counter() - wall_start, 1)}s")
    print("Done. Start the MLflow UI with:")
    print(f"  cd {ROOT}")
    print(f"  mlflow ui --backend-store-uri {TRACKING_URI}")


if __name__ == "__main__":
    main()
