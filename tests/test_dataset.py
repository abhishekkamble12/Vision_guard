"""Tests for dataset loading, splits, preprocessing, and image validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.dataset import MVTecDatasetLoader, discover_categories
from src.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageValidationError,
    preprocess_batch_for_model,
    resize_mask_nearest,
    validate_and_load_image,
)
from tests.conftest import make_png_bytes


def test_discover_categories(mvtec_sample_dir: Path) -> None:
    cats = discover_categories(mvtec_sample_dir)
    assert cats == ["bottle", "tile"]


def test_dataset_loader_splits_and_masks(mvtec_sample_dir: Path) -> None:
    loader = MVTecDatasetLoader(base_dir=mvtec_sample_dir, img_size=(128, 128))
    split = loader.load_splits("bottle", val_split=0.2, seed=42)

    assert split.X_train.shape == (8, 128, 128, 3)
    assert split.X_val.shape == (2, 128, 128, 3)
    assert split.X_test.shape == (6, 128, 128, 3)
    assert split.masks_test.shape == (6, 128, 128)

    # Normal train & val sets must contain only label 0 (zero leakage)
    assert np.all(split.y_train == 0)
    assert np.all(split.y_val == 0)
    assert int(split.y_test.sum()) == 3

    # Masks must remain strictly binary {0, 1}
    assert set(np.unique(split.masks_test).tolist()).issubset({0, 1})
    # Good test images have empty masks; defective test images have non-empty masks
    good_idx = np.where(split.y_test == 0)[0]
    bad_idx = np.where(split.y_test == 1)[0]
    assert split.masks_test[good_idx].sum() == 0
    assert np.all(split.masks_test[bad_idx].sum(axis=(1, 2)) > 0)

    tensors = split.to_tensors(batch_size=4)
    assert tensors["X_train_tensor"].shape == (8, 3, 128, 128)
    assert tensors["X_train_tensor"].dtype == torch.float32


def test_nearest_mask_resize_preserves_binary_values() -> None:
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[10:30, 10:30] = 255
    mask_img = Image.fromarray(arr)
    resized = resize_mask_nearest(mask_img, (128, 128))
    assert resized.shape == (128, 128)
    assert set(np.unique(resized).tolist()) == {0, 1}


def test_imagenet_preprocessing_shape_and_values() -> None:
    imgs = torch.ones(2, 3, 128, 128, dtype=torch.float32) * 0.5
    out = preprocess_batch_for_model(imgs, target_size=(224, 224), normalize_imagenet=True)
    assert out.shape == (2, 3, 224, 224)
    for c in range(3):
        expected = (0.5 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert torch.allclose(out[:, c], torch.full_like(out[:, c], expected), atol=1e-5)


def test_image_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"", filename="empty.png")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not-an-image", filename="bad.png")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(make_png_bytes(), filename="notes.txt")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(make_png_bytes(width=8, height=8), filename="tiny.png")

    valid = validate_and_load_image(make_png_bytes(width=64, height=64), filename="ok.png")
    assert valid.mode == "RGB"
    assert valid.size == (64, 64)
