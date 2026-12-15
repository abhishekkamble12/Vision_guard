"""Nearest-neighbor anomaly scoring (PyTorch chunked cdist & FAISS) and validation thresholding."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.anomaly.faiss_index import FaissNearestNeighborIndex
from src.anomaly.heatmap import upsample_patch_scores
from src.models.base import BaseFeatureExtractor


@dataclass
class TimingStats:
    """Detailed latency breakdown in milliseconds per image."""

    feature_extraction_ms: float
    nn_search_ms: float
    total_ms: float


class AnomalyScorer:
    """Scores query patches against a normal memory bank using PyTorch or FAISS."""

    SUPPORTED_BACKENDS = ("torch", "faiss_flat", "faiss_ivf", "faiss_hnsw")

    def __init__(
        self,
        memory_bank: torch.Tensor,
        backend: str = "faiss_flat",
        chunk_size: int = 1024,
        device: torch.device | str = "cpu",
    ) -> None:
        self.backend = backend.lower()
        if self.backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported scoring backend '{backend}'. "
                f"Choose from: {', '.join(self.SUPPORTED_BACKENDS)}"
            )
        self.chunk_size = max(1, int(chunk_size))
        self.device = torch.device(device)
        self.memory_bank = memory_bank.detach().to(dtype=torch.float32)

        self.faiss_index: FaissNearestNeighborIndex | None = None
        if self.backend.startswith("faiss_"):
            self.faiss_index = FaissNearestNeighborIndex(
                embed_dim=int(self.memory_bank.shape[1]),
                index_type=self.backend,
            )
            self.faiss_index.build(self.memory_bank)
        else:
            self.memory_bank = self.memory_bank.to(self.device)

    @torch.no_grad()
    def score_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Compute minimum Euclidean distance from each patch to the normal memory bank.

        Args:
            patches: Tensor of shape (B, P, D).

        Returns:
            Tensor of shape (B, P) containing minimum Euclidean distances on CPU.
        """
        if patches.ndim != 3:
            raise ValueError(f"Expected (B, P, D) patches, got {tuple(patches.shape)}")
        b, p, d = patches.shape
        flat = patches.reshape(b * p, d).to(dtype=torch.float32)

        if self.faiss_index is not None:
            dists, _ = self.faiss_index.search(flat, k=1, return_euclidean=True)
            return torch.from_numpy(dists[:, 0]).reshape(b, p)

        # PyTorch exact chunked cdist to bound peak memory
        flat_dev = flat.to(self.memory_bank.device)
        min_chunks: list[torch.Tensor] = []
        for start in range(0, flat_dev.shape[0], self.chunk_size):
            q_chunk = flat_dev[start : start + self.chunk_size]
            d_chunk = torch.cdist(q_chunk, self.memory_bank, p=2.0)
            min_chunks.append(d_chunk.min(dim=1)[0].cpu())
        return torch.cat(min_chunks, dim=0).reshape(b, p)

    @staticmethod
    def _sync_if_cuda(device: torch.device) -> None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def score_batch(
        self,
        extractor: BaseFeatureExtractor,
        imgs: torch.Tensor,
        output_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, TimingStats]:
        """Extract features, score patches, and upsample heatmaps for a batch (B, 3, H, W)."""
        out_size = output_size or (int(imgs.shape[-2]), int(imgs.shape[-1]))

        self._sync_if_cuda(extractor.device)
        t0 = time.perf_counter()
        patches, grid_size = extractor.extract_patches(imgs)
        self._sync_if_cuda(extractor.device)
        t1 = time.perf_counter()

        min_dists = self.score_patches(patches)  # (B, P)
        self._sync_if_cuda(self.device)
        t2 = time.perf_counter()

        image_scores = min_dists.max(dim=1)[0].numpy().astype(np.float32)
        heatmaps = upsample_patch_scores(min_dists, grid_size=grid_size, output_size=out_size)
        t3 = time.perf_counter()

        b = max(1, int(imgs.shape[0]))
        timing = TimingStats(
            feature_extraction_ms=((t1 - t0) / b) * 1000.0,
            nn_search_ms=((t2 - t1) / b) * 1000.0,
            total_ms=((t3 - t0) / b) * 1000.0,
        )
        return image_scores, heatmaps, timing

    @torch.no_grad()
    def score_loader(
        self,
        extractor: BaseFeatureExtractor,
        loader: DataLoader,
        output_size: tuple[int, int] | None = None,
        warmup_batches: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, TimingStats]:
        """Score an entire DataLoader and return concatenated scores, heatmaps, and avg timings."""
        if warmup_batches > 0:
            for i, batch in enumerate(loader):
                if i >= warmup_batches:
                    break
                imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
                _ = self.score_batch(extractor, imgs, output_size=output_size)

        scores_list: list[np.ndarray] = []
        heatmaps_list: list[np.ndarray] = []
        total_feat_ms = 0.0
        total_nn_ms = 0.0
        total_ms = 0.0
        total_images = 0

        for batch in loader:
            imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
            b = int(imgs.shape[0])
            s, hmap, t_stat = self.score_batch(extractor, imgs, output_size=output_size)
            scores_list.append(s)
            heatmaps_list.append(hmap)
            total_feat_ms += t_stat.feature_extraction_ms * b
            total_nn_ms += t_stat.nn_search_ms * b
            total_ms += t_stat.total_ms * b
            total_images += b

        if total_images == 0:
            raise ValueError("Cannot score an empty DataLoader.")

        avg_timing = TimingStats(
            feature_extraction_ms=total_feat_ms / total_images,
            nn_search_ms=total_nn_ms / total_images,
            total_ms=total_ms / total_images,
        )
        return (
            np.concatenate(scores_list, axis=0),
            np.concatenate(heatmaps_list, axis=0),
            avg_timing,
        )


def calibrate_threshold(val_scores: np.ndarray, percentile: float = 95.0) -> float:
    """Compute anomaly decision threshold from normal validation scores only."""
    if val_scores.size == 0:
        raise ValueError("Validation scores array is empty.")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {percentile}")
    return float(np.percentile(val_scores, percentile))
