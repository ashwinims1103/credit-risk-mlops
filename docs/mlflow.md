# MLflow Experiment Tracking

## What is MLflow?

MLflow is an open-source platform for managing the ML lifecycle. In this project
we use it for **experiment tracking** — recording which models were trained, what
parameters they used, and how they performed.

## Why this project uses MLflow

Without tracking, experiment results live in scattered JSON files and notebooks.
MLflow gives us:

- A single place to compare every model variant
- Versioned model artifacts that can be loaded back later
- A web UI for visual comparison

## Key concepts

| Term | Meaning |
|------|---------|
| **Experiment** | A named collection of runs (ours is called `credit-risk`) |
| **Run** | One model training + evaluation (e.g. "logistic_regression_balanced") |
| **Parameter** | An input setting (e.g. `learning_rate=0.05`) |
| **Metric** | A measured result (e.g. `roc_auc=0.7614`) |
| **Artifact** | A file produced by the run (plots, JSONs, saved models) |
| **Tag** | Free-form metadata (e.g. `model_type=lightgbm`) |

## What is tracked

### 8 baseline runs (Phase 3 + 4)

Each baseline run logs the metrics from its `reports/metrics/<name>_metrics.json`
plus its confusion-matrix plot, without retraining.

### 1 final tuned run

The `lightgbm_balanced_tuned` run logs:

- All best hyperparameters
- ROC-AUC, PR-AUC, precision, recall, F1, accuracy
- Training / tuning time
- SHAP plots and feature importance
- The model itself (MLflow LightGBM flavor)

## How to record experiments

```bash
cd d:\DataScience\credit-risk-mlops
.venv\Scripts\python.exe scripts/track_experiments.py
```

This reads existing metric files and model artifacts — it does **not** retrain.

## How to start the MLflow UI

```bash
cd d:\DataScience\credit-risk-mlops
.venv\Scripts\mlflow.exe ui --backend-store-uri mlruns
```

Then open http://127.0.0.1:5000 in a browser.

## How to compare runs

1. Open the MLflow UI
2. Click the **credit-risk** experiment
3. Select the runs you want to compare
4. Click **Compare**

The comparison view shows parameter and metric differences side by side.

## How the final model is logged

The tuned LightGBM model is logged using `mlflow.lightgbm.log_model()`.
This stores the model in MLflow's native LightGBM format, which means it can
be loaded back with:

```python
import mlflow.lightgbm
model = mlflow.lightgbm.load_model("runs:/<run_id>/model")
```

The loaded model has `n_features_ == 236` (the corrected feature count).

## Where local data is stored

All tracking data lives in the `mlruns/` directory at the project root.
This directory is gitignored — it is local to each developer's machine.
