"""Prediction service — loads model/preprocessor once, handles the full inference pipeline."""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.features.feature_engineering import add_engineered_features
from src.features.preprocessing import get_feature_names, load_preprocessor

logger = logging.getLogger("credit_risk_api")

# Columns produced by feature engineering (not sent by the client)
_ENGINEERED_COLS = [
    "DAYS_EMPLOYED_ANOM", "AGE_YEARS", "EMPLOYED_YEARS",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON",
]


class PredictionService:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        root = Path(config_path).resolve().parent.parent
        model_path = root / self.config["models"]["tuned_dir"] / "lightgbm_balanced_tuned.joblib"
        splits_dir = str(root / self.config["data"]["splits_dir"])

        logger.info("Loading model from %s", model_path)
        self.model = joblib.load(model_path)

        logger.info("Loading preprocessor from %s", splits_dir)
        self.preprocessor = load_preprocessor(splits_dir)

        self._num_cols = list(self.preprocessor.transformers_[0][2])
        self._cat_cols = list(self.preprocessor.transformers_[1][2])
        self._expected_input_cols = self._num_cols + self._cat_cols
        self._feature_names = get_feature_names(self.preprocessor, self._num_cols, self._cat_cols)

        n_model = self.model.n_features_
        n_pre = len(self._feature_names)
        if n_model != n_pre:
            raise RuntimeError(f"Feature mismatch: model expects {n_model} but preprocessor outputs {n_pre}")

        self.n_features = n_model
        thresholds = self.config.get("risk_thresholds", {})
        self._low_threshold = thresholds.get("low", 0.30)
        self._high_threshold = thresholds.get("high", 0.60)
        logger.info("Service ready: %d features, thresholds=[%.2f, %.2f]",
                     self.n_features, self._low_threshold, self._high_threshold)

    def predict(self, applicant: dict) -> dict:
        df = pd.DataFrame([applicant])
        df = add_engineered_features(df)

        # Ensure all columns the preprocessor expects are present
        for col in self._expected_input_cols:
            if col not in df.columns:
                df[col] = np.nan

        # Reorder to match preprocessor expectation
        df = df[self._expected_input_cols]

        transformed = self.preprocessor.transform(df)
        proba = float(self.model.predict_proba(transformed)[:, 1][0])
        prediction = int(proba >= 0.5)
        risk_level = self._classify_risk(proba)

        return {
            "prediction": prediction,
            "risk_probability": round(proba, 4),
            "risk_level": risk_level,
        }

    def _classify_risk(self, proba: float) -> str:
        if proba < self._low_threshold:
            return "LOW"
        if proba < self._high_threshold:
            return "MEDIUM"
        return "HIGH"
