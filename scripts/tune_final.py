"""
Tuning-only script — resumes from completed Phase 3 + 4 baseline artifacts.

Tunes lightgbm_balanced via RandomizedSearchCV, evaluates once on the
untouched test set, and saves the final model + metrics + plots.

Run from the project root:
    python scripts/tune_final.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV

from src.features.preprocessing import load_preprocessor
from src.models.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    save_metrics,
)
from src.models.train import save_model


def load_splits(splits_dir: Path):
    X_train = pd.read_csv(splits_dir / "X_train.csv", index_col=0)
    X_test  = pd.read_csv(splits_dir / "X_test.csv",  index_col=0)
    y_train = pd.read_csv(splits_dir / "y_train.csv", index_col=0).squeeze("columns")
    y_test  = pd.read_csv(splits_dir / "y_test.csv",  index_col=0).squeeze("columns")
    return X_train, X_test, y_train, y_test


def main():
    wall_start = time.perf_counter()

    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    SPLITS_DIR  = ROOT / config["data"]["splits_dir"]
    TUNED_DIR   = ROOT / config["models"]["tuned_dir"]
    METRICS_DIR = ROOT / config["reports"]["metrics_dir"]
    FIGURES_DIR = ROOT / config["reports"]["figures_dir"]
    RAND        = config["random_state"]

    for d in (TUNED_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── Load data + preprocessor ─────────────────────────────────────────────
    print("Loading splits ...")
    X_train_raw, X_test_raw, y_train, y_test = load_splits(SPLITS_DIR)
    preprocessor = load_preprocessor(str(SPLITS_DIR))
    X_train = preprocessor.transform(X_train_raw)
    X_test  = preprocessor.transform(X_test_raw)
    print(f"  X_train: {X_train.shape}   X_test: {X_test.shape}")
    print(f"  y_train: {y_train.shape}   y_test: {y_test.shape}")

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    print(f"  Class distribution: {neg:,} neg / {pos:,} pos")

    # ── Tuning config ────────────────────────────────────────────────────────
    # n_jobs=1 inside the estimator prevents nested parallelism when
    # RandomizedSearchCV forks workers with n_jobs=-1
    base_model = LGBMClassifier(
        class_weight="balanced", random_state=RAND, verbose=-1, n_jobs=1,
    )

    param_dist = {
        "n_estimators":     [100, 200, 300],
        "num_leaves":       [31, 50, 70, 100],
        "max_depth":        [-1, 5, 7, 10],
        "learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "subsample":        [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_alpha":        [0, 0.01, 0.1],
        "reg_lambda":       [0, 0.01, 0.1],
        "min_child_samples": [10, 20, 50],
    }

    n_iter = 10
    cv = 3
    total_fits = n_iter * cv

    print(f"\n{'='*60}")
    print("TUNING lightgbm_balanced")
    print(f"{'='*60}")
    print(f"  Rows         : {X_train.shape[0]:,}")
    print(f"  Features     : {X_train.shape[1]}")
    print(f"  n_iter       : {n_iter}")
    print(f"  cv           : {cv}")
    print(f"  Total fits   : {total_fits}")
    print(f"  scoring      : roc_auc")
    print(f"  Search space :")
    for k, v in param_dist.items():
        print(f"    {k:<22} {v}")
    print()

    search = RandomizedSearchCV(
        base_model,
        param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=RAND,
        n_jobs=-1,
        verbose=2,
        refit=True,
    )

    tune_start = time.perf_counter()
    search.fit(X_train, y_train)
    tuning_time = round(time.perf_counter() - tune_start, 2)

    best_params = search.best_params_
    best_cv_auc = round(search.best_score_, 4)
    tuned_model = search.best_estimator_

    print(f"\nTuning complete in {tuning_time}s")
    print(f"Best CV ROC-AUC: {best_cv_auc}")
    print(f"Best params:\n{json.dumps(best_params, indent=2, default=str)}")

    save_model(tuned_model, str(TUNED_DIR / "lightgbm_balanced_tuned.joblib"))

    # ── Final test evaluation (single pass) ──────────────────────────────────
    print(f"\n{'='*60}")
    print("FINAL TEST SET EVALUATION")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    final_metrics = evaluate_model(
        tuned_model, X_test, y_test,
        "lightgbm_balanced_tuned",
        training_time=tuning_time,
    )
    pred_time = round(time.perf_counter() - t0, 4)

    final_metrics["prediction_time_s"] = pred_time
    final_metrics["best_params"] = best_params
    final_metrics["best_cv_roc_auc"] = best_cv_auc
    final_metrics["tuning_time_s"] = tuning_time

    print(f"\n  Model             : {final_metrics['model']}")
    print(f"  Best CV ROC-AUC   : {best_cv_auc}")
    print(f"  Test ROC-AUC      : {final_metrics['roc_auc']}")
    print(f"  Test PR-AUC       : {final_metrics['pr_auc']}")
    print(f"  Accuracy          : {final_metrics['accuracy']}")
    print(f"  Precision         : {final_metrics['precision']}")
    print(f"  Recall            : {final_metrics['recall']}")
    print(f"  F1                : {final_metrics['f1']}")
    print(f"  Confusion matrix  : {final_metrics['confusion_matrix']}")
    print(f"  Tuning time       : {tuning_time}s")
    print(f"  Prediction time   : {pred_time}s")

    save_metrics(final_metrics, str(METRICS_DIR / "final_model_metrics.json"))

    plot_confusion_matrix(
        tuned_model, X_test, y_test,
        "lightgbm_balanced_tuned",
        str(FIGURES_DIR / "cm_lightgbm_balanced_tuned.png"),
    )
    plot_roc_curves(
        {"lightgbm_balanced_tuned": tuned_model},
        X_test, y_test,
        str(FIGURES_DIR / "roc_lightgbm_balanced_tuned.png"),
    )
    plot_pr_curves(
        {"lightgbm_balanced_tuned": tuned_model},
        X_test, y_test,
        str(FIGURES_DIR / "pr_lightgbm_balanced_tuned.png"),
    )

    print(f"\nTotal wall time: {round(time.perf_counter() - wall_start, 1)}s")
    print("Done.")


if __name__ == "__main__":
    main()
