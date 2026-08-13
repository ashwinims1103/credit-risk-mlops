"""
Phase 5 — SHAP explainability analysis.

Loads the tuned LightGBM model and the Phase 2.3 preprocessor,
computes SHAP values on a reproducible sample of the held-out test set,
and generates global/local explanations + the resume-claim investigation.

Run from the project root:
    python scripts/run_shap.py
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

from src.explainability.shap_explainer import (
    ENGINEERED_FEATURES,
    analyze_engineered_feature_contribution,
    compute_shap_values,
    create_explainer,
    explain_applicant,
    feature_importance_df,
    load_and_transform,
    load_model,
    sample_data,
    save_bar_plot,
    save_local_plot,
    save_summary_plot,
)


def main():
    t0 = time.perf_counter()

    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)

    SPLITS_DIR  = str(ROOT / config["data"]["splits_dir"])
    TUNED_DIR   = ROOT / config["models"]["tuned_dir"]
    METRICS_DIR = ROOT / config["reports"]["metrics_dir"]
    FIGURES_DIR = ROOT / config["reports"]["figures_dir"]
    RAND = config["random_state"]
    SAMPLE_N = 1000

    for d in (METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── Load model + data ────────────────────────────────────────────────────
    print("Loading model and data ...")
    model = load_model(str(TUNED_DIR / "lightgbm_balanced_tuned.joblib"))
    X_test_df, y_test, feature_names = load_and_transform(SPLITS_DIR)

    n_model_features = model.n_features_
    n_transformed    = len(feature_names)
    print(f"  Model expects {n_model_features} features")
    print(f"  Preprocessor outputs {n_transformed} features")
    assert n_model_features == n_transformed, (
        f"MISMATCH: model expects {n_model_features} but preprocessor outputs {n_transformed}"
    )
    print(f"  Feature alignment verified: {n_transformed} == {n_model_features}")

    # ── Sample ───────────────────────────────────────────────────────────────
    X_sample = sample_data(X_test_df, n=SAMPLE_N, random_state=RAND)
    y_sample = y_test.loc[X_sample.index]
    print(f"\nSHAP sample: {len(X_sample)} rows (random_state={RAND})")
    print(f"  defaults in sample: {int(y_sample.sum())}")

    # ── SHAP ─────────────────────────────────────────────────────────────────
    print("\nCreating TreeExplainer ...")
    explainer = create_explainer(model)

    print("Computing SHAP values ...")
    shap_start = time.perf_counter()
    sv = compute_shap_values(explainer, X_sample)
    shap_time = round(time.perf_counter() - shap_start, 2)
    print(f"  Done in {shap_time}s  shape={sv.shape}")

    # ── Global: feature importance ───────────────────────────────────────────
    imp = feature_importance_df(sv, feature_names)
    imp.to_csv(str(METRICS_DIR / "shap_feature_importance.csv"), index=False)
    print(f"\nTop 20 features by mean |SHAP|:")
    print(imp.head(20).to_string(index=False))

    # ── Global plots ─────────────────────────────────────────────────────────
    print("\nSaving global plots ...")
    save_summary_plot(sv, X_sample, str(FIGURES_DIR / "shap_summary.png"))
    save_bar_plot(sv, X_sample, str(FIGURES_DIR / "shap_bar.png"))
    print("  Saved: shap_summary.png, shap_bar.png")

    # ── Engineered features analysis ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print("ENGINEERED FEATURE ANALYSIS")
    print(f"{'='*60}")

    eng_result = analyze_engineered_feature_contribution(sv, feature_names, y_sample)
    print(f"  Overall SHAP contribution of engineered features: {eng_result['overall_shap_contribution_pct']:.2f}%")
    print(f"  Among actual defaulters:                          {eng_result['default_shap_contribution_pct']:.2f}%")
    print(f"  % of defaulters with >=1 eng. feature in top 5:   {eng_result['pct_defaults_with_eng_in_top5']:.2f}%")
    print(f"  (sample contained {eng_result['n_defaults_in_sample']} defaulters)")

    # Where do engineered features rank?
    for feat in ENGINEERED_FEATURES:
        row = imp[imp["feature"] == feat]
        if not row.empty:
            r = int(row["rank"].values[0])
            v = float(row["mean_abs_shap"].values[0])
            print(f"    {feat:<25} rank={r:<4}  mean_abs_shap={v:.4f}")
        else:
            print(f"    {feat:<25} NOT FOUND in transformed features")

    eng_result_path = str(METRICS_DIR / "engineered_features_analysis.json")
    with open(eng_result_path, "w") as f:
        json.dump(eng_result, f, indent=2)
    print(f"\n  Saved: {eng_result_path}")

    # ── Resume claim investigation ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RESUME CLAIM INVESTIGATION")
    print(f"{'='*60}")
    print(f'  Original claim: "67% of defaults linked to 5 key engineered features"')
    print()
    # Find the 5 top engineered features by SHAP importance
    eng_rows = imp[imp["feature"].isin(ENGINEERED_FEATURES)].head(5)
    top5_eng_names = eng_rows["feature"].tolist()
    print(f"  Top 5 engineered features: {top5_eng_names}")
    print(f"  Overall SHAP share:     {eng_result['overall_shap_contribution_pct']:.2f}%")
    print(f"  Default SHAP share:     {eng_result['default_shap_contribution_pct']:.2f}%")
    print(f"  Defaults with top-5:    {eng_result['pct_defaults_with_eng_in_top5']:.2f}%")

    # ── Local explanation ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("LOCAL EXPLANATION EXAMPLE")
    print(f"{'='*60}")

    # Pick a defaulter from the sample for illustration
    default_indices = y_sample[y_sample == 1].index
    if len(default_indices) > 0:
        example_idx = default_indices[0]
    else:
        example_idx = X_sample.index[0]

    row = X_sample.loc[[example_idx]]
    local = explain_applicant(model, explainer, row, feature_names, top_n=10)
    print(f"  Applicant index  : {example_idx}")
    print(f"  Probability      : {local['default_probability']}")
    print(f"  Risk label       : {local['risk_label']}")
    print(f"  Top risk factors :")
    for f in local["top_risk_factors"][:5]:
        print(f"    {f['feature']:<35} +{f['shap_contribution']:.4f}")
    print(f"  Top protective   :")
    for f in local["top_protective_factors"][:5]:
        print(f"    {f['feature']:<35} {f['shap_contribution']:.4f}")

    with open(str(METRICS_DIR / "example_local_explanation.json"), "w") as f:
        json.dump(local, f, indent=2)
    print(f"  Saved: example_local_explanation.json")

    # Local SHAP waterfall plot
    sv_row = compute_shap_values(explainer, row)
    save_local_plot(explainer, sv_row[0], row, str(FIGURES_DIR / "shap_local_example.png"))
    print(f"  Saved: shap_local_example.png")

    print(f"\nTotal wall time: {round(time.perf_counter() - t0, 1)}s")
    print("Done.")


if __name__ == "__main__":
    main()
