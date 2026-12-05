"""Intégration MLflow pour les expériences Spark MLlib."""

from __future__ import annotations

from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from spark_ml.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI


def setup_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT,
) -> str:
    """Configure le tracking URI et active l'expérience. Retourne experiment_id."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return MlflowClient().create_experiment(experiment_name)
    return exp.experiment_id


def log_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    artifact_paths: list[str] | None = None,
) -> str:
    """Ouvre un run MLflow, log params/metrics/tags/artifacts, retourne run_id."""
    setup_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        for path in artifact_paths or []:
            mlflow.log_artifact(path)
        return run.info.run_id
