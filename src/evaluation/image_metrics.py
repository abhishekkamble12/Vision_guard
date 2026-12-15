"""Image-level anomaly detection evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_image_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    """Compute image-level AUROC, F1, precision, recall, and accuracy."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (scores_arr >= threshold).astype(np.int64)

    auroc: float | None = None
    if np.unique(y_true_arr).size >= 2:
        auroc = float(roc_auc_score(y_true_arr, scores_arr))

    return {
        "image_auroc": auroc,
        "image_f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "image_precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "image_recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "image_accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "threshold": float(threshold),
    }
