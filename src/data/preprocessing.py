"""Image validation, tensor conversion, and preprocessing helpers."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})


class ImageValidationError(ValueError):
    """Raised when an uploaded or input image fails validation."""


def validate_and_load_image(
    data: bytes,
    filename: str | None = None,
    min_size: int = 16,
) -> Image.Image:
    """Validate raw image bytes and return an RGB PIL Image."""
    if not data:
        raise ImageValidationError("Image payload is empty.")

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(f"Unsupported image extension: '{ext}'.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image: {exc}") from exc

    w, h = rgb.size
    if w < min_size or h < min_size:
        raise ImageValidationError(f"Image dimensions ({w}x{h}) are below minimum {min_size}x{min_size}.")

    return rgb


def pil_to_tensor(img: Image.Image, target_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Convert an RGB PIL Image to a float32 CHW tensor in [0, 1]."""
    rgb = img.convert("RGB")
    if target_size is not None and rgb.size != (target_size[1], target_size[0]):
        rgb = rgb.resize((target_size[1], target_size[0]), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def preprocess_batch_for_model(
    imgs: torch.Tensor,
    target_size: tuple[int, int] = (224, 224),
    normalize_imagenet: bool = True,
) -> torch.Tensor:
    """Resize a (B, C, H, W) tensor batch and optionally apply ImageNet normalization."""
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(0)
    out = imgs.to(dtype=torch.float32)
    if out.shape[-2:] != target_size:
        out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
    if normalize_imagenet:
        mean = torch.tensor(IMAGENET_MEAN, dtype=out.dtype, device=out.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=out.dtype, device=out.device).view(1, 3, 1, 1)
        out = (out - mean) / std
    return out


def resize_mask_nearest(mask_img: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    """Resize a mask image with nearest-neighbor interpolation and binarize to {0, 1}."""
    resized = mask_img.convert("L").resize((target_size[1], target_size[0]), Image.NEAREST)
    arr = np.asarray(resized, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)
