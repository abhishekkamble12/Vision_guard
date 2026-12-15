"""Heatmap generation, binary mask prediction, and overlay visualization."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def upsample_patch_scores(
    min_dists: torch.Tensor,
    grid_size: tuple[int, int],
    output_size: tuple[int, int],
) -> np.ndarray:
    """Reshape (B, P) patch scores into (B, H_grid, W_grid) and bilinearly upsample."""
    b, p = min_dists.shape
    h_g, w_g = grid_size
    if h_g * w_g != p:
        raise ValueError(f"Grid {grid_size} does not match patch count {p}.")

    grid = min_dists.reshape(b, 1, h_g, w_g).to(dtype=torch.float32)
    hmap = F.interpolate(grid, size=output_size, mode="bilinear", align_corners=False)
    return hmap.squeeze(1).detach().cpu().numpy()


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Normalize a 2D anomaly heatmap to [0, 1] for visualization."""
    h_min = float(np.min(heatmap))
    h_max = float(np.max(heatmap))
    if h_max - h_min < 1e-8:
        return np.zeros_like(heatmap, dtype=np.float32)
    return ((heatmap - h_min) / (h_max - h_min)).astype(np.float32)


def predict_binary_mask(heatmap: np.ndarray, threshold: float) -> np.ndarray:
    """Convert continuous anomaly map (H, W) into a binary defect mask {0, 1}."""
    return (heatmap >= threshold).astype(np.uint8)


def render_heatmap_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a normalized anomaly heatmap over an RGB image (H, W, 3) -> uint8 RGB."""
    if image_rgb.dtype != np.uint8:
        img_u8 = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    else:
        img_u8 = image_rgb

    h, w = img_u8.shape[:2]
    norm_map = normalize_heatmap(heatmap)
    if norm_map.shape != (h, w):
        norm_map = cv2.resize(norm_map, (w, h), interpolation=cv2.INTER_LINEAR)

    cmap = matplotlib.colormaps[colormap]
    colored = (cmap(norm_map)[:, :, :3] * 255.0).astype(np.uint8)
    overlay = cv2.addWeighted(img_u8, 1.0 - alpha, colored, alpha, 0.0)
    return overlay


def render_colored_heatmap(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Render a standalone colored heatmap RGB uint8 image."""
    norm_map = normalize_heatmap(heatmap)
    cmap = matplotlib.colormaps[colormap]
    return (cmap(norm_map)[:, :, :3] * 255.0).astype(np.uint8)


def save_image_rgb(image_rgb: np.ndarray, path: str | Path) -> Path:
    """Save an RGB uint8 numpy array to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_rgb).save(out)
    return out
