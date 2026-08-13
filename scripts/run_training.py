"""
Full training pipeline — Phases 3 and 4.

Run from the project root:
    python scripts/run_training.py

Phases executed:
    3   — Logistic Regression baseline (default + class_weight="balanced")
    4   — Advanced models: Random Forest, XGBoost, LightGBM
    4.2 — Hyperparameter tuning of the best model (RandomizedSearchCV, cv=3)
    Final — One evaluation on the untouched test set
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
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from src.features.preprocessing import load_preprocessor
from src.models.evaluate import (
    build_comparison_table,
    evaluate_model,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    save_metrics,
)
from src.models.predict import ScaledModel
from src.models.train import (
    get_baseline_models,
    get_tuning_params,
    load_model,
    save_model,
    train_model,
    tune_model,
)

# ─── helpers ─────────────────────────────────────────────────────────────────

def load_splits(splits_dir: str):
    d = Path(splits_dir)
    print(f"Loading splits from {d} ...")
    X_train = pd.read_csv(d / "X_train.csv", index_col=0)
    X_test  = pd.read_csv(d / "X_test.csv",  index_col=0)
    y_train = pd.read_csv(d / "y_train.csv", index_col=0).squeeze("columns")
    y_test  = pd.read_csv(d / "y_test.csv",  index_col=0).squeeze("columns")
    print(f"  X_train: {X_train.shape}   X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def preprocess_splits(X_train, X_test, preprocessor):
    print("Applying fitted preprocessor ...")
    X_train_t = preprocessor.transform(X_train)
    X_test_t  = preprocessor.transform(X_test)
    print(f"  X_train_t: {X_train_t.shape}   X_test_t: {X_test_t.shape}")
    return X_train_t, X_test_t


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    wall_start = time.perf_counter()

    # ── Config ───────────────────────────────────────────────────────────────
    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    SPLITS_DIR   = ROOT / config["data"]["splits_dir"]
    MODELS_DIR   = ROOT / config["models"]["baseline_dir"]
    TUNED_DIR    = ROOT / config["models"]["tuned_dir"]
    METRICS_DIR  = ROOT / config["reports"]["metrics_dir"]
    FIGURES_DIR  = ROOT / config["reports"]["figures_dir"]
    RAND         = config["random_state"]

    for d in (MODELS_DIR, TUNED_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = load_splits(SPLITS_DIR)
    preprocessor = load_preprocessor(str(SPLITS_DIR))
    X_train, X_test = preprocess_splits(X_train_raw, X_test_raw, preprocessor)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = round(neg / pos, 2)
    print(f"\nClass distribution: {neg:,} negative / {pos:,} positive → scale_pos_weight = {scale_pos_weight}")

    # LR is sensitive to feature scale; add StandardScaler fitted on X_train only
    # Tree-based models are scale-invariant and use X_train / X_test directly
    lr_scaler = StandardScaler()
    X_train_lr = lr_scaler.fit_transform(X_train)
    X_test_lr  = lr_scaler.transform(X_test)
    print(f"StandardScaler fitted for LR variants (mean≈0, std≈1)")

    # ── Phase 3 + 4: Train and evaluate all baseline models ──────────────────
    print("\n" + "="*60)
    print("PHASE 3 + 4 — Baseline model comparison")
    print("="*60)

    model_defs   = get_baseline_models(random_state=RAND, scale_pos_weight=scale_pos_weight)
    trained      = {}
    all_metrics  = []

    for name, model in model_defs.items():
        # LR variants use scaled data; tree models use unscaled preprocessed data
        X_tr = X_train_lr if "logistic" in name else X_train
        X_te = X_test_lr  if "logistic" in name else X_test

        print(f"\n[{name}]")
        fitted, elapsed = train_model(model, X_tr, y_train)
        # Wrap LR in ScaledModel so all downstream evaluation/plots use one X_test
        eval_model = ScaledModel(lr_scaler, fitted) if "logistic" in name else fitted
        metrics = evaluate_model(eval_model, X_test, y_test, name, training_time=elapsed)
        print(f"  ROC-AUC={metrics['roc_auc']}  PR-AUC={metrics['pr_auc']}  "
              f"F1={metrics['f1']}  time={elapsed}s")

        trained[name] = eval_model
        all_metrics.append(metrics)
        save_model(fitted, str(MODELS_DIR / f"{name}.joblib"))
        save_metrics(metrics, str(METRICS_DIR / f"{name}_metrics.json"))
        plot_confusion_matrix(eval_model, X_test, y_test, name,
                               str(FIGURES_DIR / f"cm_{name}.png"))

    # ── Model comparison ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    comparison = build_comparison_table(all_metrics,
                                        str(METRICS_DIR / "model_comparison.csv"))
    print(comparison.to_string(index=False))

    plot_roc_curves(trained, X_test, y_test, str(FIGURES_DIR / "roc_comparison.png"))
    plot_pr_curves(trained,  X_test, y_test, str(FIGURES_DIR / "pr_comparison.png"))
    # ── Phase 4.2: Tune best model ───────────────────────────────────────────
    print("\n" + "="*60)
    print("PHASE 4.2 — Hyperparameter tuning")
    print("="*60)

    best_name = comparison.iloc[0]["model"]
    print(f"Best model from comparison: {best_name}")

    param_dist = get_tuning_params(best_name, scale_pos_weight=scale_pos_weight)
    n_iter = 10 if "random_forest" in best_name else 20
    print(f"Running RandomizedSearchCV  n_iter={n_iter}  cv=3  scoring=roc_auc")

    # Fresh unfitted copy keeps the same class / tree_method / verbosity settings
    base_for_tuning = clone(model_defs[best_name])
    X_tune_tr = X_train_lr if "logistic" in best_name else X_train

    tuned_model, best_params, tuning_time = tune_model(
        best_name, base_for_tuning, param_dist,
        X_tune_tr, y_train,
        n_iter=n_iter, cv=3, random_state=RAND,
    )
    print(f"\nTuning complete in {tuning_time}s")
    print(f"Best params: {json.dumps(best_params, indent=2, default=str)}")

    save_model(tuned_model, str(TUNED_DIR / f"{best_name}_tuned.joblib"))
    tuned_eval = ScaledModel(lr_scaler, tuned_model) if "logistic" in best_name else tuned_model

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL TEST SET EVALUATION")
    print("="*60)

    t0 = time.perf_counter()
    final_metrics = evaluate_model(tuned_eval, X_test, y_test,
                                   f"{best_name}_tuned", training_time=tuning_time)
    final_metrics["prediction_time_s"] = round(time.perf_counter() - t0, 4)
    final_metrics["best_params"] = best_params

    print(f"\n  Model            : {final_metrics['model']}")
    print(f"  ROC-AUC          : {final_metrics['roc_auc']}")
    print(f"  PR-AUC           : {final_metrics['pr_auc']}")
    print(f"  Accuracy         : {final_metrics['accuracy']}")
    print(f"  Precision        : {final_metrics['precision']}")
    print(f"  Recall           : {final_metrics['recall']}")
    print(f"  F1               : {final_metrics['f1']}")
    print(f"  Confusion matrix : {final_metrics['confusion_matrix']}")
    print(f"  Training time    : {tuning_time}s (includes CV search)")
    print(f"  Prediction time  : {final_metrics['prediction_time_s']}s")

    save_metrics(final_metrics, str(METRICS_DIR / "final_model_metrics.json"))
    plot_confusion_matrix(tuned_eval, X_test, y_test,
                          f"{best_name}_tuned",
                          str(FIGURES_DIR / f"cm_{best_name}_tuned.png"))
    plot_roc_curves({f"{best_name}_tuned": tuned_eval}, X_test, y_test,
                    str(FIGURES_DIR / f"roc_{best_name}_tuned.png"))
    plot_pr_curves({f"{best_name}_tuned": tuned_eval}, X_test, y_test,
                   str(FIGURES_DIR / f"pr_{best_name}_tuned.png"))

    print(f"\nTotal wall time: {round(time.perf_counter() - wall_start, 1)}s")
    print("Done. Artifacts written to reports/ and models/")


if __name__ == "__main__":
    main()
