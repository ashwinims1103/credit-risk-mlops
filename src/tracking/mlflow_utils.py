"""Thin MLflow wrappers — keep tracking concerns out of training code."""
from pathlib import Path

import mlflow
import mlflow.lightgbm


def init_tracking(tracking_uri: str = "mlruns", experiment_name: str = "credit-risk") -> str:
    """Set tracking URI and create/get the named experiment. Returns experiment ID."""
    uri = Path(tracking_uri).resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    return exp.experiment_id


def start_run(run_name: str, tags: dict = None):
    """Context-manager wrapper — returns the active run."""
    return mlflow.start_run(run_name=run_name, tags=tags)


def log_params(params: dict) -> None:
    mlflow.log_params(params)


def log_metrics(metrics: dict) -> None:
    mlflow.log_metrics(metrics)


def log_tags(tags: dict) -> None:
    mlflow.set_tags(tags)


def log_artifact(local_path: str) -> None:
    if Path(local_path).exists():
        mlflow.log_artifact(local_path)


def log_artifacts_dir(local_dir: str) -> None:
    if Path(local_dir).is_dir():
        mlflow.log_artifacts(local_dir)


def log_lightgbm_model(model, artifact_path: str = "model", input_example=None):
    """Log a LightGBM model using the native MLflow flavor."""
    mlflow.lightgbm.log_model(model, artifact_path=artifact_path, input_example=input_example)


def load_lightgbm_model(model_uri: str):
    """Load a LightGBM model back from an MLflow artifact URI."""
    return mlflow.lightgbm.load_model(model_uri)


def end_run() -> None:
    mlflow.end_run()


def get_active_run_id() -> str | None:
    run = mlflow.active_run()
    return run.info.run_id if run else None
