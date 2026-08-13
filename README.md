# Explainable Credit-Risk Scoring — End-to-End MLOps

![CI](https://github.com/ashwinims1103/credit-risk-mlops/actions/workflows/ci.yml/badge.svg)

This repository is a production-oriented credit risk scoring ML project:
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

## Testing
```bash
# All tests (requires model artifacts)
pytest tests/ -q --tb=short

# Unit tests only (no model artifacts needed — runs in CI)
pytest tests/ -q --tb=short -m "not integration"
```

## API
```bash
uvicorn api.main:app --reload        # local
docker compose up -d                 # container
```

## CI/CD
A GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push and PR:
- **unit-tests** — runs all non-integration tests on Python 3.12
- **docker-smoke** — builds the Docker image, starts the container, and hits `/health`, `/`, and `/predict`

The Docker smoke test **fails** (does not skip) if model artifacts are missing.

### Model artifacts in the repo
Two small inference-time files are committed so CI can build and test the Docker image:
- `data/processed/splits/preprocessor.joblib` (15 KB)
- `models/tuned/lightgbm_balanced_tuned.joblib` (690 KB)

Large training data, baseline models, MLflow state, and notebooks remain gitignored.

## Project structure
- `data/` — raw / interim / processed data
- `notebooks/` — EDA and experiments
- `src/` — reusable code
- `tests/` — unit tests
- `configs/` — config files
- `docs/` — documentation & model cards
