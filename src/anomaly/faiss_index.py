"""FAISS nearest-neighbor memory bank index with Euclidean distance calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import faiss
import numpy as np
import torch

if sys.platform == "darwin":
    faiss.omp_set_num_threads(1)


class FaissNearestNeighborIndex:
    """Wrapper around FAISS FlatL2, IVFFlat, and HNSWFlat indices.

    Note: FAISS L2 indices return *squared* L2 distances. When `return_euclidean=True`
    (the default), distances are converted via `sqrt(max(d2, 0))` so scores match
    PyTorch `torch.cdist` Euclidean distances.
    """

    SUPPORTED_TYPES = ("faiss_flat", "faiss_ivf", "faiss_hnsw")

    def __init__(
        self,
        embed_dim: int,
        index_type: str = "faiss_flat",
        nlist: int = 64,
        nprobe: int = 8,
        hnsw_m: int = 32,
        ef_search: int = 64,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.index_type = index_type.lower()
        if self.index_type not in self.SUPPORTED_TYPES:
            raise ValueError(
                f"Unsupported FAISS index type '{index_type}'. "
                f"Choose from: {', '.join(self.SUPPORTED_TYPES)}"
            )
        self.nlist = nlist
        self.nprobe = nprobe
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search
        self.index: faiss.Index | None = None

    @staticmethod
    def _to_float32_numpy(arr: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            np_arr = arr.detach().cpu().numpy()
        else:
            np_arr = np.asarray(arr)
        return np.ascontiguousarray(np_arr, dtype=np.float32)

    def build(self, embeddings: np.ndarray | torch.Tensor) -> None:
        """Build and populate the FAISS index from normal patch embeddings (N, D)."""
        vecs = self._to_float32_numpy(embeddings)
        if vecs.ndim != 2 or vecs.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected embeddings of shape (N, {self.embed_dim}), got {vecs.shape}"
            )
        n_vecs = vecs.shape[0]
        if n_vecs == 0:
            raise ValueError("Cannot build FAISS index with zero vectors.")

        if self.index_type == "faiss_flat":
            index = faiss.IndexFlatL2(self.embed_dim)
            index.add(vecs)
        elif self.index_type == "faiss_ivf":
            eff_nlist = max(1, min(self.nlist, n_vecs // 4 if n_vecs >= 8 else n_vecs))
            quantizer = faiss.IndexFlatL2(self.embed_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embed_dim, eff_nlist, faiss.METRIC_L2)
            index.train(vecs)
            index.add(vecs)
            index.nprobe = min(self.nprobe, eff_nlist)
        elif self.index_type == "faiss_hnsw":
            index = faiss.IndexHNSWFlat(self.embed_dim, self.hnsw_m, faiss.METRIC_L2)
            index.hnsw.efSearch = self.ef_search
            index.add(vecs)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported index type: {self.index_type}")

        self.index = index

    def search(
        self,
        queries: np.ndarray | torch.Tensor,
        k: int = 1,
        return_euclidean: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search k nearest neighbors for queries of shape (Q, D)."""
        if self.index is None:
            raise RuntimeError("FAISS index has not been built or loaded yet.")
        q = self._to_float32_numpy(queries)
        if q.ndim != 2 or q.shape[1] != self.embed_dim:
            raise ValueError(f"Expected queries of shape (Q, {self.embed_dim}), got {q.shape}")

        distances, indices = self.index.search(q, k)
        if return_euclidean:
            distances = np.sqrt(np.maximum(distances, 0.0))
        return distances, indices

    def save(self, path: str | Path) -> Path:
        if self.index is None:
            raise RuntimeError("Cannot save an uninitialized FAISS index.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out))
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        index_type: str = "faiss_flat",
    ) -> FaissNearestNeighborIndex:
        idx = faiss.read_index(str(path))
        wrapper = cls(embed_dim=idx.d, index_type=index_type)
        wrapper.index = idx
        return wrapper

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0
