"""Normal feature memory bank construction, persistence, and metadata versioning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.anomaly.coreset import subsample_memory_bank
from src.models.base import BaseFeatureExtractor


@dataclass
class MemoryBankMetadata:
    """Metadata describing how a normal memory bank was constructed and calibrated."""

    category: str
    model_name: str
    embed_dim: int
    num_patches: int
    input_size: tuple[int, int]
    grid_size: tuple[int, int]
    sampling_method: str = "full"
    sampling_ratio: float = 1.0
    seed: int = 42
    threshold: float | None = None
    threshold_percentile: float = 95.0
    memory_mb: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryBankArtifact:
    """In-memory bundle of normal patch embeddings and their metadata."""

    embeddings: torch.Tensor
    metadata: MemoryBankMetadata


def memory_size_mb(bank: torch.Tensor) -> float:
    """Compute tensor memory footprint in megabytes (float32 = 4 bytes/element)."""
    return float((bank.numel() * bank.element_size()) / (1024**2))


@torch.no_grad()
def build_memory_bank(
    extractor: BaseFeatureExtractor,
    train_loader: DataLoader,
    sampling_method: str = "full",
    ratio: float = 1.0,
    seed: int = 42,
    proj_dim: int | None = 128,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Extract normal training patch embeddings and optionally subsample them.

    Important: Only pass normal training samples (never validation or test samples).
    """
    chunks: list[torch.Tensor] = []
    grid_size: tuple[int, int] | None = None

    for batch in train_loader:
        imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
        patches, grid = extractor.extract_patches(imgs)
        grid_size = grid
        chunks.append(patches.reshape(-1, patches.shape[-1]).cpu())

    if not chunks or grid_size is None:
        raise ValueError("Cannot build memory bank from an empty DataLoader.")

    full_bank = torch.cat(chunks, dim=0).contiguous()
    subsampled = subsample_memory_bank(
        full_bank,
        ratio=ratio,
        method=sampling_method,
        seed=seed,
        proj_dim=proj_dim,
    )
    return subsampled.contiguous(), grid_size


def save_memory_bank(artifact: MemoryBankArtifact, base_path: str | Path) -> tuple[Path, Path]:
    """Persist memory bank tensor (.pt) and metadata JSON (.json) safely without pickle dicts."""
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    tensor_path = base.with_suffix(".pt")
    meta_path = base.with_suffix(".json")

    tensor = artifact.embeddings.detach().cpu().to(dtype=torch.float32)
    artifact.metadata.num_patches = int(tensor.shape[0])
    artifact.metadata.embed_dim = int(tensor.shape[1])
    artifact.metadata.memory_mb = round(memory_size_mb(tensor), 4)

    torch.save(tensor, tensor_path)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(artifact.metadata), f, indent=2)

    return tensor_path, meta_path


def load_memory_bank(
    base_path: str | Path, map_location: str | torch.device = "cpu"
) -> MemoryBankArtifact:
    """Load memory bank tensor and JSON metadata."""
    base = Path(base_path)
    tensor_path = base.with_suffix(".pt")
    meta_path = base.with_suffix(".json")
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Memory bank tensor not found: {tensor_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Memory bank metadata not found: {meta_path}")

    embeddings = torch.load(tensor_path, map_location=map_location, weights_only=True)
    with meta_path.open("r", encoding="utf-8") as f:
        raw_meta = json.load(f)

    raw_meta["input_size"] = tuple(raw_meta["input_size"])
    raw_meta["grid_size"] = tuple(raw_meta["grid_size"])
    metadata = MemoryBankMetadata(**raw_meta)
    return MemoryBankArtifact(embeddings=embeddings, metadata=metadata)
