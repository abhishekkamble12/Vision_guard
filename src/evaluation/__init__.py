"""Evaluation metrics, robustness sweeps, and failure analysis."""

from src.evaluation.failure_analysis import analyze_failures
from src.evaluation.image_metrics import compute_image_metrics
from src.evaluation.pixel_metrics import (
    calibrate_pixel_threshold,
    compute_aupro,
    compute_pixel_metrics,
)
from src.evaluation.robustness import (
    DEFAULT_PERTURBATIONS,
    apply_perturbation,
    evaluate_robustness,
)

__all__ = [
    "compute_image_metrics",
    "calibrate_pixel_threshold",
    "compute_aupro",
    "compute_pixel_metrics",
    "DEFAULT_PERTURBATIONS",
    "apply_perturbation",
    "evaluate_robustness",
    "analyze_failures",
]
