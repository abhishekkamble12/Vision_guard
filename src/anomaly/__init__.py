"""Anomaly detection memory bank, coreset, FAISS indexing, scoring, and heatmaps."""

from src.anomaly.coreset import greedy_coreset_indices, subsample_memory_bank
from src.anomaly.faiss_index import FaissNearestNeighborIndex
from src.anomaly.heatmap import (
    normalize_heatmap,
    predict_binary_mask,
    render_colored_heatmap,
    render_heatmap_overlay,
    save_image_rgb,
    upsample_patch_scores,
)
from src.anomaly.memory_bank import (
    MemoryBankArtifact,
    MemoryBankMetadata,
    build_memory_bank,
    load_memory_bank,
    memory_size_mb,
    save_memory_bank,
)
from src.anomaly.scoring import AnomalyScorer, TimingStats, calibrate_threshold

__all__ = [
    "greedy_coreset_indices",
    "subsample_memory_bank",
    "FaissNearestNeighborIndex",
    "normalize_heatmap",
    "predict_binary_mask",
    "render_colored_heatmap",
    "render_heatmap_overlay",
    "save_image_rgb",
    "upsample_patch_scores",
    "MemoryBankArtifact",
    "MemoryBankMetadata",
    "build_memory_bank",
    "load_memory_bank",
    "memory_size_mb",
    "save_memory_bank",
    "AnomalyScorer",
    "TimingStats",
    "calibrate_threshold",
]
