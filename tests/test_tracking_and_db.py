"""Tests for SQLAlchemy database history and MLflow experiment tracking."""

from __future__ import annotations

from pathlib import Path

from src.db.models import InspectionRecord
from src.db.session import DatabaseManager
from src.tracking.mlflow_logger import MLflowTracker


def test_database_inspection_crud_and_metrics(tmp_path: Path) -> None:
    db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    db.init_db()

    rec1 = InspectionRecord(
        inspection_id="insp_001",
        filename="good.png",
        category="bottle",
        model="resnet18",
        backend="faiss_flat",
        prediction="normal",
        anomaly_score=0.12,
        threshold=0.45,
        processing_time_ms=15.5,
        heatmap_url="/artifacts/insp_001_heatmap.png",
        overlay_url="/artifacts/insp_001_overlay.png",
        mask_url="/artifacts/insp_001_mask.png",
        original_url="/artifacts/insp_001_original.png",
    )
    rec2 = InspectionRecord(
        inspection_id="insp_002",
        filename="bad.png",
        category="bottle",
        model="dinov2_vits14",
        backend="faiss_flat",
        prediction="anomaly",
        anomaly_score=0.88,
        threshold=0.48,
        processing_time_ms=25.5,
        heatmap_url="/artifacts/insp_002_heatmap.png",
        overlay_url="/artifacts/insp_002_overlay.png",
        mask_url="/artifacts/insp_002_mask.png",
        original_url="/artifacts/insp_002_original.png",
    )

    db.save_inspection(rec1)
    db.save_inspection(rec2)

    fetched = db.get_inspection("insp_002")
    assert fetched is not None
    assert fetched.prediction == "anomaly"

    rows = db.list_inspections(limit=10)
    assert len(rows) == 2

    summary = db.get_metrics_summary()
    assert summary["total_inspections"] == 2
    assert summary["anomalies_detected"] == 1
    assert summary["normal_products"] == 1
    assert summary["avg_processing_time_ms"] == 20.5


def test_mlflow_tracker_logs_run(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    artifact = tmp_path / "sample.txt"
    artifact.write_text("ok", encoding="utf-8")

    tracker = MLflowTracker(tracking_uri=tracking_uri, experiment_name="TestVG", enabled=True)
    run_id = tracker.log_experiment(
        run_name="unit_test_run",
        params={"model": "resnet18", "category": "bottle"},
        metrics={"image_auroc": 1.0, "pixel_auroc": 0.97},
        artifact_paths=[artifact],
    )
    assert run_id is not None
