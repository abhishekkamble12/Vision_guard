"""Controlled image perturbation and robustness evaluation suite."""

from __future__ import annotations

from typing import Final

import numpy as np
import torch
import torchvision.transforms.functional as TF

from src.anomaly.scoring import AnomalyScorer
from src.evaluation.image_metrics import compute_image_metrics
from src.evaluation.pixel_metrics import compute_pixel_metrics
from src.models.base import BaseFeatureExtractor

DEFAULT_PERTURBATIONS: Final[tuple[str, ...]] = (
    "Original",
    "Low Brightness (0.5x)",
    "Gaussian Noise",
    "Gaussian Blur",
    "90° Rotation",
)


def apply_perturbation(
    imgs: torch.Tensor,
    mode: str,
    seed: int = 42,
    noise_std: float = 0.08,
    masks: np.ndarray | None = None,
) -> tuple[torch.Tensor, np.ndarray | None]:
    """Apply a controlled perturbation to a batch of images (B, 3, H, W) in [0, 1]."""
    if mode == "Original":
        return imgs, masks
    if mode == "Low Brightness (0.5x)":
        return torch.clamp(imgs * 0.5, 0.0, 1.0), masks
    if mode == "Gaussian Noise":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(imgs.shape, generator=gen, dtype=imgs.dtype) * noise_std
        return torch.clamp(imgs + noise.to(imgs.device), 0.0, 1.0), masks
    if mode == "Gaussian Blur":
        return TF.gaussian_blur(imgs, kernel_size=5, sigma=1.5), masks
    if mode == "90° Rotation":
        rot_imgs = torch.rot90(imgs, k=1, dims=[2, 3])
        rot_masks = np.rot90(masks, k=1, axes=(1, 2)).copy() if masks is not None else None
        return rot_imgs, rot_masks
    raise ValueError(
        f"Unknown perturbation mode '{mode}'. Supported: {', '.join(DEFAULT_PERTURBATIONS)}"
    )


def evaluate_robustness(
    extractor: BaseFeatureExtractor,
    scorer: AnomalyScorer,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    threshold: float,
    masks_test: np.ndarray | None = None,
    pixel_threshold: float | None = None,
    conditions: tuple[str, ...] = DEFAULT_PERTURBATIONS,
    seed: int = 42,
    batch_size: int = 16,
) -> list[dict[str, object]]:
    """Evaluate anomaly detection performance across controlled perturbations."""
    records: list[dict[str, object]] = []
    n = x_test.shape[0]

    for mode in conditions:
        x_pert, m_pert = apply_perturbation(x_test, mode=mode, seed=seed, masks=masks_test)
        scores_parts: list[np.ndarray] = []
        hmap_parts: list[np.ndarray] = []

        for start in range(0, n, batch_size):
            batch = x_pert[start : start + batch_size]
            s, hmap, _ = scorer.score_batch(extractor, batch)
            scores_parts.append(s)
            hmap_parts.append(hmap)

        all_scores = np.concatenate(scores_parts, axis=0)
        all_hmaps = np.concatenate(hmap_parts, axis=0)
        img_m = compute_image_metrics(y_test, all_scores, threshold=threshold)

        row: dict[str, object] = {
            "condition": mode,
            "model": extractor.model_name,
            "image_auroc": img_m["image_auroc"],
            "image_f1": img_m["image_f1"],
        }
        if m_pert is not None:
            px_thr = pixel_threshold if pixel_threshold is not None else threshold
            px_m = compute_pixel_metrics(m_pert, all_hmaps, threshold=px_thr)
            row["pixel_auroc"] = px_m["pixel_auroc"]
            row["aupro"] = px_m["aupro"]
        records.append(row)

    return records
