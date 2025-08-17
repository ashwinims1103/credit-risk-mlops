# Explainable Credit-Risk Scoring — Project Scaffold

This repository is a starter scaffold for an end-to-end credit risk scoring ML project:
- Data ingestion & EDA
- Feature engineering & baseline models
- Advanced models + HPO
- Explainability & fairness (SHAP)
- Model registry (MLflow) and deployment (FastAPI + Docker)
- Monitoring (Evidently) and scheduling

## Quickstart
1. Create and activate a Python venv (see Phase 0 instructions).
2. `pip install -r requirements.txt`
3. Place raw dataset in `data/raw/`.
4. Run notebooks in `notebooks/01_eda.ipynb`.

## Project structure
- `data/` — raw / interim / processed data
- `notebooks/` — EDA and experiments
- `src/` — reusable code
- `tests/` — unit tests
- `configs/` — config files
- `docs/` — documentation & model cards
