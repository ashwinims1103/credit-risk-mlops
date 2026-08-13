# FastAPI Model Serving

## What FastAPI is

FastAPI is a Python web framework for building HTTP APIs. It is fast, generates
automatic interactive documentation (Swagger UI), and uses Pydantic for request
validation.

## Why the API accepts raw applicant features

The model was trained on 236 transformed features, but the API does NOT expect
the client to send 236 columns. Instead, the client sends the original
applicant-level fields (e.g. income, credit amount, employment days). The API
internally applies:

```
Raw JSON → feature engineering → ColumnTransformer → 236 features → LightGBM
```

This keeps the client simple and ensures the same preprocessing used during
training is applied at inference time.

## Prediction flow

```
POST /predict  { applicant data }
       ↓
  Pydantic validation
       ↓
  add_engineered_features()    (same as training)
       ↓
  preprocessor.transform()     (same fitted ColumnTransformer)
       ↓
  model.predict_proba()        (tuned LightGBM)
       ↓
  { prediction, risk_probability, risk_level }
```

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness check — returns `{"status": "healthy"}` |
| GET | `/` | Service info — model name, version, feature count |
| POST | `/predict` | Predict default probability for one applicant |
| GET | `/docs` | Interactive Swagger UI documentation |
| GET | `/redoc` | Alternative ReDoc documentation |

## Risk levels

| Probability | Level |
|-------------|-------|
| < 0.30 | LOW |
| 0.30 – 0.59 | MEDIUM |
| ≥ 0.60 | HIGH |

Thresholds are configured in `configs/config.yaml` under `risk_thresholds`.
These are application-level classification labels, not optimized business
decision thresholds.

## Error handling

| HTTP Code | Meaning |
|-----------|---------|
| 200 | Success |
| 422 | Invalid request (validation error) |
| 500 | Internal prediction error |
| 503 | Model not loaded |

Stack traces are never exposed to the client.

## How to start the API

```bash
cd d:\DataScience\credit-risk-mlops
.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/docs for the Swagger UI.

## Example curl request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @api/examples/sample_request.json
```

## Example response

```json
{
  "prediction": 0,
  "risk_probability": 0.3142,
  "risk_level": "MEDIUM"
}
```
