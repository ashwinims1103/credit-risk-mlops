"""Credit Risk Prediction API — serves the tuned LightGBM model."""
import logging
import time

from fastapi import Depends, FastAPI, HTTPException

from api.dependencies import get_prediction_service
from api.schemas import (
    ApplicantRequest,
    HealthResponse,
    InfoResponse,
    PredictionResponse,
)
from api.services.prediction_service import PredictionService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("credit_risk_api")

app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "Predicts the probability of loan default for Home Credit applicants. "
        "Send raw applicant features — the API applies feature engineering and "
        "preprocessing internally."
    ),
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Liveness check."""
    return {"status": "healthy"}


@app.get("/", response_model=InfoResponse, tags=["Info"])
def info(svc: PredictionService = Depends(get_prediction_service)):
    """Basic service information."""
    return {
        "service": "Credit Risk Prediction API",
        "version": "1.0.0",
        "model": "LightGBM Balanced (tuned)",
        "model_features": svc.n_features,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(
    applicant: ApplicantRequest,
    svc: PredictionService = Depends(get_prediction_service),
):
    """Predict default probability for a single applicant."""
    t0 = time.perf_counter()
    try:
        result = svc.predict(applicant.model_dump())
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction error") from e
    latency = round(time.perf_counter() - t0, 4)
    logger.info("prediction completed  prob=%.4f  risk=%s  latency=%.4fs",
                result["risk_probability"], result["risk_level"], latency)
    return result
