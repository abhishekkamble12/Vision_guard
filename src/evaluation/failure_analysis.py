"""Failure analysis utilities for inspecting FP, FN, and poor localization examples."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.anomaly.heatmap import normalize_heatmap, predict_binary_mask


def analyze_failures(
    images: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    heatmaps: np.ndarray,
    threshold: float,
    masks_gt: np.ndarray | None = None,
    pixel_threshold: float | None = None,
    defect_types: list[str] | None = None,
    image_paths: list[str] | None = None,
    output_dir: str | Path | None = None,
    max_examples: int = 8,
) -> dict[str, object]:
    """Identify false positives, false negatives, and lowest-IoU localizations."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (scores_arr >= threshold).astype(np.int64)

    fp_indices = np.where((y_true_arr == 0) & (y_pred == 1))[0].tolist()
    fn_indices = np.where((y_true_arr == 1) & (y_pred == 0))[0].tolist()

    px_thr = pixel_threshold if pixel_threshold is not None else threshold
    sample_ious: list[tuple[int, float]] = []
    if masks_gt is not None:
        for idx in np.where(y_true_arr == 1)[0]:
            gt_m = masks_gt[idx] > 0
            pred_m = predict_binary_mask(heatmaps[idx], px_thr) > 0
            union = int(np.logical_or(gt_m, pred_m).sum())
            iou = float(np.logical_and(gt_m, pred_m).sum()) / union if union > 0 else 1.0
            sample_ious.append((int(idx), iou))
        sample_ious.sort(key=lambda x: x[1])

    worst_loc = sample_ious[:max_examples]
    summary = {
        "total_samples": int(len(y_true_arr)),
        "false_positives_count": len(fp_indices),
        "false_negatives_count": len(fn_indices),
        "false_positive_indices": fp_indices[:max_examples],
        "false_negative_indices": fn_indices[:max_examples],
        "worst_localization_samples": [
            {
                "index": idx,
                "iou": round(iou, 4),
                "score": round(float(scores_arr[idx]), 4),
                "defect_type": defect_types[idx] if defect_types else None,
                "path": image_paths[idx] if image_paths else None,
            }
            for idx, iou in worst_loc
        ],
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "failure_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        selected = list(dict.fromkeys(fp_indices[:3] + fn_indices[:3] + [i for i, _ in worst_loc[:3]]))
        if selected:
            fig, axes = plt.subplots(len(selected), 4, figsize=(12, 3 * len(selected)))
            if len(selected) == 1:
                axes = np.expand_dims(axes, axis=0)
            for row, idx in enumerate(selected):
                img = np.clip(images[idx], 0.0, 1.0)
                hmap = normalize_heatmap(heatmaps[idx])
                pred_mask = predict_binary_mask(heatmaps[idx], px_thr)
                gt_mask = masks_gt[idx] if masks_gt is not None else np.zeros_like(pred_mask)

                tag = "FP" if idx in fp_indices else ("FN" if idx in fn_indices else "Low-IoU")
                axes[row, 0].imshow(img)
                axes[row, 0].set_title(f"{tag} #{idx} ({defect_types[idx] if defect_types else ''})")
                axes[row, 1].imshow(gt_mask, cmap="gray")
                axes[row, 1].set_title("GT Mask")
                axes[row, 2].imshow(img)
                axes[row, 2].imshow(hmap, cmap="jet", alpha=0.45)
                axes[row, 2].set_title(f"Score {scores_arr[idx]:.3f}")
                axes[row, 3].imshow(pred_mask, cmap="gray")
                axes[row, 3].set_title("Pred Mask")
                for col in range(4):
                    axes[row, col].axis("off")

            plt.tight_layout()
            fig.savefig(out_path / "failure_cases.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    return summary
