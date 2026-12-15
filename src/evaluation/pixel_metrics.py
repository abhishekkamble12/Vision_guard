"""Pixel-level anomaly localization metrics: Pixel AUROC, Pixel F1, Pixel IoU, and AUPRO."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import f1_score, roc_auc_score


def calibrate_pixel_threshold(
    val_heatmaps: np.ndarray,
    percentile: float = 99.0,
) -> float:
    """Calibrate pixel defect mask threshold on normal validation heatmaps only."""
    if val_heatmaps.size == 0:
        raise ValueError("Validation heatmaps array is empty.")
    return float(np.percentile(val_heatmaps, percentile))


def compute_aupro(
    masks: np.ndarray,
    heatmaps: np.ndarray,
    max_fpr: float = 0.30,
    num_thresholds: int = 100,
) -> float | None:
    """Compute Area Under the Per-Region Overlap (AUPRO) curve up to max_fpr.

    Standard MVTec AD localization metric:
    1. Extract 8-connected components for every anomalous ground-truth mask.
    2. Sweep thresholds over predicted heatmaps.
    3. Compute average per-region overlap (PRO) and false positive rate on normal pixels.
    4. Integrate PRO vs normalized FPR in [0, max_fpr].
    """
    gt = (np.asarray(masks) > 0).astype(np.uint8)
    preds = np.asarray(heatmaps, dtype=np.float64)
    if gt.shape != preds.shape:
        raise ValueError(f"Shape mismatch: masks {gt.shape} vs heatmaps {preds.shape}")

    # Collect connected defect regions across all images
    regions: list[tuple[int, np.ndarray, int]] = []
    for idx in range(gt.shape[0]):
        if gt[idx].any():
            labeled, n_comp = cc_label(gt[idx])
            for comp_id in range(1, n_comp + 1):
                comp_mask = labeled == comp_id
                area = int(comp_mask.sum())
                if area > 0:
                    regions.append((idx, comp_mask, area))

    normal_pixels = gt == 0
    total_normal = int(normal_pixels.sum())
    if not regions or total_normal == 0:
        return None

    min_val = float(preds.min())
    max_val = float(preds.max())
    if max_val - min_val < 1e-12:
        return 0.0

    # Include quantile + linear thresholds for smooth curve coverage
    quantiles = np.linspace(0.0, 1.0, num_thresholds)
    thresh_q = np.quantile(preds, quantiles)
    thresh_lin = np.linspace(min_val, max_val, num_thresholds)
    thresholds = np.unique(np.concatenate([thresh_q, thresh_lin]))[::-1]

    fprs: list[float] = []
    pros: list[float] = []

    for thr in thresholds:
        binary = preds >= thr
        fpr = float(binary[normal_pixels].sum()) / total_normal

        region_overlaps = [
            float(binary[img_idx][comp_mask].sum()) / area
            for img_idx, comp_mask, area in regions
        ]
        pro = float(np.mean(region_overlaps))

        fprs.append(fpr)
        pros.append(pro)

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)

    order = np.argsort(fpr_arr)
    fpr_arr = fpr_arr[order]
    pro_arr = pro_arr[order]

    # Restrict to FPR <= max_fpr and interpolate boundary at max_fpr
    mask_keep = fpr_arr <= max_fpr
    fpr_sub = fpr_arr[mask_keep]
    pro_sub = pro_arr[mask_keep]

    if fpr_sub.size == 0:
        return 0.0

    if fpr_sub[0] > 0.0:
        fpr_sub = np.insert(fpr_sub, 0, 0.0)
        pro_sub = np.insert(pro_sub, 0, 0.0)

    if fpr_sub[-1] < max_fpr:
        pro_at_max = float(np.interp(max_fpr, fpr_arr, pro_arr))
        fpr_sub = np.append(fpr_sub, max_fpr)
        pro_sub = np.append(pro_sub, pro_at_max)

    fpr_norm = fpr_sub / max_fpr
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz_fn(pro_sub, fpr_norm))


def compute_pixel_metrics(
    masks: np.ndarray,
    heatmaps: np.ndarray,
    threshold: float,
    max_fpr: float = 0.30,
) -> dict[str, float | None]:
    """Compute Pixel AUROC, Pixel F1, Pixel IoU, and AUPRO."""
    gt = (np.asarray(masks) > 0).astype(np.uint8)
    preds = np.asarray(heatmaps, dtype=np.float64)
    if gt.shape != preds.shape:
        raise ValueError(f"Shape mismatch: masks {gt.shape} vs heatmaps {preds.shape}")

    gt_flat = gt.reshape(-1)
    preds_flat = preds.reshape(-1)
    bin_flat = (preds_flat >= threshold).astype(np.uint8)

    pixel_auroc: float | None = None
    if np.unique(gt_flat).size >= 2:
        pixel_auroc = float(roc_auc_score(gt_flat, preds_flat))

    pixel_f1 = float(f1_score(gt_flat, bin_flat, zero_division=0))

    intersection = int(np.logical_and(gt_flat == 1, bin_flat == 1).sum())
    union = int(np.logical_or(gt_flat == 1, bin_flat == 1).sum())
    pixel_iou = float(intersection / union) if union > 0 else 1.0

    aupro = compute_aupro(gt, preds, max_fpr=max_fpr)

    return {
        "pixel_auroc": pixel_auroc,
        "aupro": aupro,
        "pixel_f1": pixel_f1,
        "pixel_iou": pixel_iou,
        "pixel_threshold": float(threshold),
    }
