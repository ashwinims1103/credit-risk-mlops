"""Prediction utilities — thin wrapper for consistent API."""
import numpy as np


def predict_proba(model, X) -> np.ndarray:
    """Return probability of positive class (default = 1)."""
    return model.predict_proba(X)[:, 1]


def predict_binary(model, X, threshold: float = 0.5) -> np.ndarray:
    """Return binary label using the given probability threshold."""
    return (predict_proba(model, X) >= threshold).astype(int)


class ScaledModel:
    """Wraps a fitted model + fitted scaler so callers use one consistent X_test.

    Training script fits LR on scaled data.  This wrapper lets the rest of the
    evaluation/plotting pipeline pass the same unscaled X_test to every model.
    """

    def __init__(self, scaler, model):
        self.scaler = scaler
        self.model = model

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))
