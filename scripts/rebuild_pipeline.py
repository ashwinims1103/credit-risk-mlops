"""
Rebuild the full pipeline after fixing the DAYS_EMPLOYED_ANOM column detection bug.

This script:
1. Reloads raw data and applies feature engineering
2. Rebuilds the preprocessor using get_column_lists() (fixes bool column exclusion)
3. Retrains the final LightGBM model with the already-selected best parameters
4. Evaluates once on the untouched test set
5. Reruns SHAP analysis
6. Saves all corrected artifacts

Run from the project root:
    python scripts/rebuild_pipeline.py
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

from src.features.feature_engineering import add_engineered_features, get_high_missing_columns
from src.features.preprocessing import (
    build_preprocessor,
    get_column_lists,
    get_feature_names,
    make_train_test_split,
    save_preprocessor,
    save_splits,
    split_features_target,
)
from src.models.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    save_metrics,
)
from src.models.train import save_model
from src.explainability.shap_explainer import (
    ENGINEERED_FEATURES,
    analyze_engineered_feature_contribution,
    compute_shap_values,
    create_explainer,
    explain_applicant,
    feature_importance_df,
    sample_data,
    save_bar_plot,
    save_local_plot,
    save_summary_plot,
)


def main():
    wall_start = time.perf_counter()

    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    SPLITS_DIR  = ROOT / config["data"]["splits_dir"]
    TUNED_DIR   = ROOT / config["models"]["tuned_dir"]
    METRICS_DIR = ROOT / config["reports"]["metrics_dir"]
    FIGURES_DIR = ROOT / config["reports"]["figures_dir"]
    RAND        = config["random_state"]

    for d in (SPLITS_DIR, TUNED_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── 1. Load raw data and apply feature engineering ───────────────────────
    print("Loading raw data ...")
    raw_path = ROOT / config["data"]["raw_train"]
    app_train = pd.read_csv(raw_path)
    print(f"  Raw: {app_train.shape}")

    app_train_clean = add_engineered_features(app_train)
    print(f"  After feature engineering: {app_train_clean.shape}")

    high_miss = get_high_missing_columns(app_train_clean, threshold=config["missing_threshold"])
    app_train_clean = app_train_clean.drop(columns=high_miss)
    print(f"  After dropping {len(high_miss)} high-missing cols: {app_train_clean.shape}")

    # ── 2. Split ─────────────────────────────────────────────────────────────
    X, y = split_features_target(app_train_clean, target_col=config["target_column"])
    X_train, X_test, y_train, y_test = make_train_test_split(
        X, y, test_size=config["test_size"], random_state=RAND
    )
    print(f"  X_train: {X_train.shape}  X_test: {X_test.shape}")

    # ── 3. Build preprocessor with FIXED column detection ────────────────────
    num_cols, cat_cols = get_column_lists(X_train)
    print(f"\n  Numerical cols: {len(num_cols)}  Categorical cols: {len(cat_cols)}")

    # Verify all engineered features are present
    all_cols = set(num_cols) | set(cat_cols)
    for feat in ENGINEERED_FEATURES:
        status = "OK" if feat in all_cols else "MISSING"
        print(f"    {feat:<25} {status}")
    missing = set(ENGINEERED_FEATURES) - all_cols
    assert not missing, f"Engineered features still missing: {missing}"

    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)

    X_train_t = preprocessor.transform(X_train)
    X_test_t  = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor, num_cols, cat_cols)

    print(f"\n  Transformed: X_train={X_train_t.shape}  X_test={X_test_t.shape}")
    print(f"  Feature names count: {len(feature_names)}")

    # Save splits + preprocessor
    save_splits(X_train, X_test, y_train, y_test, str(SPLITS_DIR))
    save_preprocessor(preprocessor, str(SPLITS_DIR))
    print("  Splits and preprocessor saved.")

    # ── 4. Retrain LightGBM with fixed best params (no new search) ───────────
    print(f"\n{'='*60}")
    print("RETRAINING LightGBM with corrected features")
    print(f"{'='*60}")

    model = LGBMClassifier(
        n_estimators=200, num_leaves=31, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=0, reg_lambda=0,
        min_child_samples=20, class_weight="balanced",
        random_state=RAND, verbose=-1, n_jobs=-1,
    )
    t0 = time.perf_counter()
    model.fit(X_train_t, y_train)
    train_time = round(time.perf_counter() - t0, 2)
    print(f"  Training complete in {train_time}s")
    print(f"  Model n_features_: {model.n_features_}")
    assert model.n_features_ == len(feature_names)

    save_model(model, str(TUNED_DIR / "lightgbm_balanced_tuned.joblib"))

    # ── 5. Final evaluation ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("FINAL TEST SET EVALUATION")
    print(f"{'='*60}")

    metrics = evaluate_model(model, X_test_t, y_test, "lightgbm_balanced_tuned", training_time=train_time)
    print(f"  ROC-AUC   : {metrics['roc_auc']}")
    print(f"  PR-AUC    : {metrics['pr_auc']}")
    print(f"  Accuracy  : {metrics['accuracy']}")
    print(f"  Precision : {metrics['precision']}")
    print(f"  Recall    : {metrics['recall']}")
    print(f"  F1        : {metrics['f1']}")
    print(f"  CM        : {metrics['confusion_matrix']}")

    save_metrics(metrics, str(METRICS_DIR / "final_model_metrics.json"))
    plot_confusion_matrix(model, X_test_t, y_test, "lightgbm_balanced_tuned",
                          str(FIGURES_DIR / "cm_lightgbm_balanced_tuned.png"))
    plot_roc_curves({"lightgbm_balanced_tuned": model}, X_test_t, y_test,
                    str(FIGURES_DIR / "roc_lightgbm_balanced_tuned.png"))
    plot_pr_curves({"lightgbm_balanced_tuned": model}, X_test_t, y_test,
                   str(FIGURES_DIR / "pr_lightgbm_balanced_tuned.png"))

    # ── 6. SHAP ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SHAP ANALYSIS (corrected model)")
    print(f"{'='*60}")

    X_test_df = pd.DataFrame(X_test_t, columns=feature_names, index=X_test.index)
    X_sample = sample_data(X_test_df, n=1000, random_state=RAND)
    y_sample = y_test.loc[X_sample.index]
    print(f"  Sample: {len(X_sample)} rows, {int(y_sample.sum())} defaults")

    explainer = create_explainer(model)
    sv = compute_shap_values(explainer, X_sample)
    print(f"  SHAP shape: {sv.shape}")

    # Global importance
    imp = feature_importance_df(sv, feature_names)
    imp.to_csv(str(METRICS_DIR / "shap_feature_importance.csv"), index=False)
    print(f"\n  Top 20 features:")
    print(imp.head(20).to_string(index=False))

    save_summary_plot(sv, X_sample, str(FIGURES_DIR / "shap_summary.png"))
    save_bar_plot(sv, X_sample, str(FIGURES_DIR / "shap_bar.png"))

    # Engineered features analysis
    eng_result = analyze_engineered_feature_contribution(sv, feature_names, y_sample)
    with open(str(METRICS_DIR / "engineered_features_analysis.json"), "w") as f:
        json.dump(eng_result, f, indent=2)

    print(f"\n  Engineered feature contribution:")
    print(f"    Overall SHAP share:  {eng_result['overall_shap_contribution_pct']:.2f}%")
    print(f"    Default SHAP share:  {eng_result['default_shap_contribution_pct']:.2f}%")
    print(f"    Defaults with eng in top5: {eng_result['pct_defaults_with_eng_in_top5']:.2f}%")
    for feat in ENGINEERED_FEATURES:
        row = imp[imp["feature"] == feat]
        if not row.empty:
            r, v = int(row["rank"].values[0]), float(row["mean_abs_shap"].values[0])
            print(f"    {feat:<25} rank={r:<4} mean_abs_shap={v:.4f}")
        else:
            print(f"    {feat:<25} NOT FOUND")

    # Local explanation
    default_idx = y_sample[y_sample == 1].index
    example_idx = default_idx[0] if len(default_idx) > 0 else X_sample.index[0]
    row_df = X_sample.loc[[example_idx]]
    local = explain_applicant(model, explainer, row_df, feature_names, top_n=10)
    with open(str(METRICS_DIR / "example_local_explanation.json"), "w") as f:
        json.dump(local, f, indent=2)
    sv_row = compute_shap_values(explainer, row_df)
    save_local_plot(explainer, sv_row[0], row_df, str(FIGURES_DIR / "shap_local_example.png"))
    print(f"\n  Local example: applicant {example_idx}, prob={local['default_probability']}")

    print(f"\nTotal wall time: {round(time.perf_counter() - wall_start, 1)}s")
    print("Done.")


if __name__ == "__main__":
    main()
