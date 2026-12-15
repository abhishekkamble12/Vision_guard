"""Tests for image metrics, pixel metrics (including AUPRO), robustness, and failure analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.anomaly.scoring import AnomalyScorer
from src.evaluation.failure_analysis import analyze_failures
from src.evaluation.image_metrics import compute_image_metrics
from src.evaluation.pixel_metrics import (
    calibrate_pixel_threshold,
    compute_aupro,
    compute_pixel_metrics,
)
from src.evaluation.robustness import apply_perturbation, evaluate_robustness
from src.models.resnet import ResNet18Extractor


def test_image_and_pixel_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    img_m = compute_image_metrics(y_true, scores, threshold=0.5)
    assert img_m["image_auroc"] == 1.0
    assert img_m["image_f1"] == 1.0

    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[2, 8:16, 8:16] = 1
    masks[3, 12:24, 12:24] = 1

    heatmaps = np.full((4, 32, 32), 0.1, dtype=np.float32)
    heatmaps[2, 8:16, 8:16] = 0.9
    heatmaps[3, 12:24, 12:24] = 0.95

    px_thr = calibrate_pixel_threshold(heatmaps[:2], percentile=99.0)
    assert px_thr < 0.5
    px_m = compute_pixel_metrics(masks, heatmaps, threshold=0.5)
    assert px_m["pixel_auroc"] == 1.0
    assert px_m["pixel_f1"] == 1.0
    assert px_m["pixel_iou"] == 1.0
    assert px_m["aupro"] is not None and px_m["aupro"] > 0.95

    aupro_val = compute_aupro(masks, heatmaps)
    assert aupro_val is not None and aupro_val > 0.95


def test_perturbations_and_robustness() -> None:
    ext = ResNet18Extractor(pretrained=False, device="cpu")
    x_norm = torch.full((2, 3, 128, 128), 0.5)
    patches, _ = ext.extract_patches(x_norm)
    scorer = AnomalyScorer(patches.reshape(-1, 384), backend="faiss_flat")

    x_test = torch.cat([torch.full((2, 3, 128, 128), 0.5), torch.rand(2, 3, 128, 128)], dim=0)
    y_test = np.array([0, 0, 1, 1])
    masks = np.zeros((4, 128, 128), dtype=np.uint8)
    masks[2:, 32:64, 32:64] = 1

    rot_img, rot_mask = apply_perturbation(x_test, "90° Rotation", masks=masks)
    assert rot_img.shape == x_test.shape
    assert rot_mask is not None and rot_mask.shape == masks.shape

    rows = evaluate_robustness(
        extractor=ext,
        scorer=scorer,
        x_test=x_test,
        y_test=y_test,
        threshold=0.2,
        masks_test=masks,
        pixel_threshold=0.2,
        batch_size=2,
    )
    assert len(rows) == 5
    assert [r["condition"] for r in rows] == [
        "Original",
        "Low Brightness (0.5x)",
        "Gaussian Noise",
        "Gaussian Blur",
        "90° Rotation",
    ]
    ext.close()


def test_failure_analysis_exports(tmp_path: Path) -> None:
    images = np.full((3, 32, 32, 3), 0.5, dtype=np.float32)
    y_true = np.array([0, 1, 1])
    scores = np.array([0.9, 0.1, 0.8])  # idx 0 is FP, idx 1 is FN
    heatmaps = np.zeros((3, 32, 32), dtype=np.float32)
    heatmaps[0, :, :] = 0.9
    masks_gt = np.zeros((3, 32, 32), dtype=np.uint8)
    masks_gt[1:, 8:16, 8:16] = 1

    summary = analyze_failures(
        images=images,
        y_true=y_true,
        scores=scores,
        heatmaps=heatmaps,
        threshold=0.5,
        masks_gt=masks_gt,
        defect_types=["good", "broken", "broken"],
        output_dir=tmp_path,
    )
    assert summary["false_positives_count"] == 1
    assert summary["false_negatives_count"] == 1
    assert (tmp_path / "failure_summary.json").is_file()
    assert (tmp_path / "failure_cases.png").is_file()
