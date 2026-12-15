"""Shared pytest fixtures for VisionGuard tests."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image


class DummyDINOv2Backbone(nn.Module):
    """Lightweight offline substitute matching DINOv2 ViT-S/14 intermediate output shape."""

    def __init__(self, embed_dim: int = 384, patch_size: int = 14) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)

    def get_intermediate_layers(self, x: torch.Tensor, n: int = 1) -> list[torch.Tensor]:
        feat = self.proj(x)  # (B, 384, 16, 16) for 224x224
        b, c, h, w = feat.shape
        return [feat.permute(0, 2, 3, 1).reshape(b, h * w, c)]


def make_png_bytes(width: int = 64, height: int = 64, color: tuple[int, int, int] = (120, 120, 120), defect: bool = False) -> bytes:
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    if defect:
        arr[height // 4 : height // 2, width // 4 : width // 2] = (255, 20, 20)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def mvtec_sample_dir(tmp_path: Path) -> Path:
    """Create a small deterministic MVTec-like directory with train/test/ground_truth."""
    rng = np.random.default_rng(42)
    root = tmp_path / "mvtec-ad"

    for category in ("bottle", "tile"):
        train_good = root / category / "train" / "good"
        test_good = root / category / "test" / "good"
        test_defect = root / category / "test" / "broken_small"
        gt_defect = root / category / "ground_truth" / "broken_small"
        for d in (train_good, test_good, test_defect, gt_defect):
            d.mkdir(parents=True, exist_ok=True)

        # 10 normal training images
        for i in range(10):
            base = np.full((64, 64, 3), 120, dtype=np.uint8)
            noise = rng.integers(-5, 6, size=(64, 64, 3), dtype=np.int16)
            img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(train_good / f"{i:03d}.png")

        # 3 normal test images
        for i in range(3):
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            Image.fromarray(img).save(test_good / f"{i:03d}.png")

        # 3 defective test images + binary masks
        for i in range(3):
            img = np.full((64, 64, 3), 120, dtype=np.uint8)
            img[16:36, 16:36] = (255, 10, 10)
            Image.fromarray(img).save(test_defect / f"{i:03d}.png")

            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[16:36, 16:36] = 255
            Image.fromarray(mask).save(gt_defect / f"{i:03d}_mask.png")

    return root
