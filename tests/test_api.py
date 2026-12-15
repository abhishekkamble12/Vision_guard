"""End-to-end API tests using FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from src.anomaly.memory_bank import MemoryBankArtifact, MemoryBankMetadata
from src.api.main import create_app
from src.api.service import InferenceService
from src.db.session import DatabaseManager
from src.models.resnet import ResNet18Extractor
from tests.conftest import make_png_bytes


def _build_test_client(tmp_path: Path) -> TestClient:
    db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'api_test.db'}")
    service = InferenceService(
        artifacts_dir=tmp_path / "artifacts",
        db_manager=db,
        device="cpu",
        pretrained=False,
        preload_models=False,
    )
    ext = ResNet18Extractor(pretrained=False, device="cpu")
    service.register_extractor("resnet18", ext)

    # Build a small normal memory bank from a uniform normal image
    normal_tensor = torch.full((2, 3, 128, 128), 120.0 / 255.0)
    patches, grid = ext.extract_patches(normal_tensor)
    bank = patches.reshape(-1, 384).cpu()

    # Calibrate threshold slightly above normal self-distance
    meta = MemoryBankMetadata(
        category="bottle",
        model_name="resnet18",
        embed_dim=384,
        num_patches=bank.shape[0],
        input_size=(128, 128),
        grid_size=grid,
        threshold=0.05,
    )
    service.register_memory_bank("resnet18", "bottle", MemoryBankArtifact(bank, meta))

    app = create_app(service=service)
    return TestClient(app)


def test_api_health_models_and_predict_flow(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert "bottle" in r_health.json()["available_memory_banks"]["resnet18"]

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) == 3

    # Valid normal image
    normal_png = make_png_bytes(width=64, height=64, color=(120, 120, 120), defect=False)
    r_pred = client.post(
        "/predict",
        files={"file": ("good.png", normal_png, "image/png")},
        data={"category": "bottle", "model": "resnet18", "backend": "faiss_flat"},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["prediction"] == "normal"
    assert body["anomaly_score"] < 0.05
    assert body["heatmap_url"].startswith("/artifacts/")

    # Fetch generated heatmap artifact
    r_art = client.get(body["heatmap_url"])
    assert r_art.status_code == 200
    assert r_art.headers["content-type"] == "image/png"

    # Defective image
    bad_png = make_png_bytes(width=64, height=64, color=(120, 120, 120), defect=True)
    r_bad = client.post(
        "/predict",
        files={"file": ("bad.png", bad_png, "image/png")},
        data={"category": "bottle", "model": "resnet18", "backend": "torch"},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["prediction"] == "anomaly"

    # Batch predict
    r_batch = client.post(
        "/predict/batch",
        files=[
            ("files", ("good.png", normal_png, "image/png")),
            ("files", ("bad.png", bad_png, "image/png")),
        ],
        data={"category": "bottle", "model": "resnet18", "backend": "faiss_flat"},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2

    # Inspection retrieval & metrics
    insp_id = body["inspection_id"]
    r_get = client.get(f"/inspections/{insp_id}")
    assert r_get.status_code == 200
    assert r_get.json()["inspection_id"] == insp_id

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["total_inspections"] == 4
    assert r_metrics.json()["anomalies_detected"] >= 1


def test_api_error_handling(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # Unsupported extension
    r_ext = client.post(
        "/predict",
        files={"file": ("readme.txt", b"hello", "text/plain")},
        data={"category": "bottle", "model": "resnet18"},
    )
    assert r_ext.status_code == 400

    # Corrupted image bytes
    r_corrupt = client.post(
        "/predict",
        files={"file": ("corrupt.png", b"not_png_bytes", "image/png")},
        data={"category": "bottle", "model": "resnet18"},
    )
    assert r_corrupt.status_code == 400

    # Missing category memory bank
    valid_png = make_png_bytes()
    r_missing = client.post(
        "/predict",
        files={"file": ("good.png", valid_png, "image/png")},
        data={"category": "cable", "model": "resnet18"},
    )
    assert r_missing.status_code == 404

    # Missing inspection ID
    r_not_found = client.get("/inspections/insp_does_not_exist")
    assert r_not_found.status_code == 404
