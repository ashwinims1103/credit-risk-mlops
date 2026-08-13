"""Model definitions, training utilities, and hyperparameter search configs."""
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV


def get_baseline_models(random_state: int = 42, scale_pos_weight: float = 11.4) -> dict:
    """Return unfitted estimators for the comparison phase (Phases 3 + 4)."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    return {
        # LR requires scaled features; the training script adds a StandardScaler before fitting
        "logistic_regression": LogisticRegression(
            max_iter=300, solver="lbfgs", random_state=random_state
        ),
        "logistic_regression_balanced": LogisticRegression(
            max_iter=300, solver="lbfgs", random_state=random_state,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=random_state, n_jobs=-1
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=random_state, n_jobs=-1,
            class_weight="balanced",
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1,
            tree_method="hist", eval_metric="logloss", verbosity=0,
        ),
        "xgboost_balanced": XGBClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1,
            tree_method="hist", eval_metric="logloss", verbosity=0,
            scale_pos_weight=scale_pos_weight,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1, verbose=-1
        ),
        "lightgbm_balanced": LGBMClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1, verbose=-1,
            class_weight="balanced",
        ),
    }


def get_tuning_params(model_name: str, scale_pos_weight: float = 11.4) -> dict:
    """Return RandomizedSearchCV parameter distributions for the given model family."""
    if "xgboost" in model_name:
        return {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [3, 4, 5, 6, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.6, 0.7, 0.8, 0.9],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
            "min_child_weight": [1, 3, 5, 7],
            "reg_alpha": [0, 0.01, 0.1, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
            "scale_pos_weight": [1, scale_pos_weight],
        }
    elif "lightgbm" in model_name:
        return {
            "n_estimators": [100, 200, 300, 500],
            "num_leaves": [31, 50, 70, 100],
            "max_depth": [-1, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0, 0.01, 0.1],
            "reg_lambda": [0, 0.01, 0.1],
            "min_child_samples": [10, 20, 50],
        }
    elif "random_forest" in model_name:
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 15, 20],
            "min_samples_leaf": [1, 3, 5, 10],
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"],
        }
    elif "logistic" in model_name:
        return {
            "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            "class_weight": [None, "balanced"],
            "solver": ["liblinear"],
            "max_iter": [1000],
        }
    raise ValueError(f"No tuning params defined for model family: {model_name}")


def train_model(model: Any, X_train, y_train) -> tuple[Any, float]:
    """Fit model and return (fitted_model, training_time_seconds)."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return model, round(time.perf_counter() - start, 2)


def tune_model(
    model_name: str,
    base_model: Any,
    param_dist: dict,
    X_train,
    y_train,
    n_iter: int = 20,
    cv: int = 3,
    random_state: int = 42,
) -> tuple[Any, dict, float]:
    """RandomizedSearchCV on training data. Returns (best_estimator, best_params, elapsed_s)."""
    search = RandomizedSearchCV(
        base_model,
        param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, round(time.perf_counter() - start, 2)


def save_model(model: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"  Saved: {path}")


def load_model(path: str) -> Any:
    return joblib.load(path)
