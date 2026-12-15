"""MLflow experiment tracking wrapper."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow

from src.utils.logging import get_logger

logger = get_logger(__name__)


def get_git_commit() -> str:
    """Return short git SHA if inside a git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class MLflowTracker:
    """Lightweight helper around MLflow for logging anomaly detection experiments."""

    def __init__(
        self,
        tracking_uri: str = "sqlite:///./mlruns/mlflow.db",
        experiment_name: str = "VisionGuard",
        enabled: bool = True,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.enabled = enabled
        if self.enabled:
            if self.tracking_uri.startswith("sqlite:///"):
                db_path = Path(self.tracking_uri.replace("sqlite:///", "", 1))
                db_path.parent.mkdir(parents=True, exist_ok=True)
            elif self.tracking_uri.startswith("file:"):
                os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)

    def log_experiment(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float | None],
        artifact_paths: list[str | Path] | None = None,
    ) -> str | None:
        """Log parameters, non-None numeric metrics, and optional artifacts to MLflow."""
        if not self.enabled:
            return None

        clean_params = {k: str(v) for k, v in params.items()}
        clean_params.setdefault("git_commit", get_git_commit())
        clean_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if v is not None and isinstance(v, (int, float))
        }

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(clean_params)
            if clean_metrics:
                mlflow.log_metrics(clean_metrics)
            if artifact_paths:
                for p in artifact_paths:
                    path = Path(p)
                    if path.is_file():
                        mlflow.log_artifact(str(path))
                    elif path.is_dir():
                        mlflow.log_artifacts(str(path))
            logger.info("Logged MLflow run %s (%s)", run.info.run_id, run_name)
            return str(run.info.run_id)
