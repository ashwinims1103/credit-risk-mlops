# Docker Containerization

## What Docker does in this project

Docker packages the FastAPI inference API, the trained LightGBM model, and the
preprocessing pipeline into a single container image. Anyone with Docker can
run the prediction service without installing Python, dependencies, or
downloading model files separately.

## What is inside the image

```
/app/
  api/            ← FastAPI application
  src/            ← feature engineering + preprocessing code
  configs/        ← config.yaml (risk thresholds, paths)
  data/processed/splits/preprocessor.joblib
  models/tuned/lightgbm_balanced_tuned.joblib
```

Training data, notebooks, MLflow artifacts, and dev tools are excluded.

## How to build the image

```bash
cd d:\DataScience\credit-risk-mlops
docker build -t credit-risk-api .
```

## How to run the container

```bash
docker run -d -p 8000:8000 --name credit-risk credit-risk-api
```

Or with docker-compose:

```bash
docker compose up -d
```

## How to test

Health check:

```bash
curl http://localhost:8000/health
```

Prediction:

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d @api/examples/sample_request.json
```

Swagger UI: http://localhost:8000/docs

## How to stop/remove the container

```bash
docker stop credit-risk && docker rm credit-risk
```

Or with compose:

```bash
docker compose down
```

## Model loading

At startup the container loads:

1. `preprocessor.joblib` — the fitted ColumnTransformer (236 output features)
2. `lightgbm_balanced_tuned.joblib` — the tuned LightGBM classifier

Both are baked into the image at build time. No network access or external
storage is needed at runtime.

## Security notes

- The container runs as a non-root user (`appuser`)
- No secrets are hard-coded
- Raw training data is excluded via `.dockerignore`
- Only inference-time dependencies are installed
