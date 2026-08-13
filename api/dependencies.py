"""FastAPI application-level dependency: shared PredictionService singleton."""
import logging
import sys
from functools import lru_cache
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work
_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

from api.services.prediction_service import PredictionService

logger = logging.getLogger("credit_risk_api")


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    config_path = str(Path(__file__).resolve().parent.parent / "configs" / "config.yaml")
    return PredictionService(config_path=config_path)
