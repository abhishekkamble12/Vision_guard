"""Configuration management, reproducibility seeding, and device resolution."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


@dataclass
class DataConfig:
    base_dir: str = "./data/mvtec-ad"
    val_split: float = 0.2
    batch_size: int = 16
    categories: list[str] = field(default_factory=lambda: list(MVTEC_CATEGORIES))


@dataclass
class ModelConfig:
    name: str = "resnet18"
    pretrained: bool = True
    device: str = "auto"
    input_size: tuple[int, int] | None = None


@dataclass
class MemoryBankConfig:
    sampling_method: str = "full"  # full | random | coreset
    ratio: float = 1.0
    coreset_proj_dim: int = 128


@dataclass
class ScoringConfig:
    backend: str = "faiss_flat"  # torch | faiss_flat | faiss_ivf | faiss_hnsw
    threshold_percentile: float = 95.0
    chunk_size: int = 1024


@dataclass
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///./mlruns/mlflow.db"
    experiment_name: str = "VisionGuard"


@dataclass
class AppConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    memory_bank: MemoryBankConfig = field(default_factory=MemoryBankConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {}
    for k, v in raw.items():
        if k in valid_fields:
            if k == "input_size" and isinstance(v, list) and len(v) == 2:
                filtered[k] = (int(v[0]), int(v[1]))
            else:
                filtered[k] = v
    return cls(**filtered)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration merged with defaults and environment overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    cfg = AppConfig(
        seed=int(raw.get("seed", 42)),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        memory_bank=_merge_dataclass(MemoryBankConfig, raw.get("memory_bank")),
        scoring=_merge_dataclass(ScoringConfig, raw.get("scoring")),
        tracking=_merge_dataclass(TrackingConfig, raw.get("tracking")),
    )

    # Environment variable overrides
    if os.getenv("DATA_DIR"):
        cfg.data.base_dir = os.environ["DATA_DIR"]
    if os.getenv("MLFLOW_TRACKING_URI"):
        cfg.tracking.tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    if os.getenv("MLFLOW_EXPERIMENT_NAME"):
        cfg.tracking.experiment_name = os.environ["MLFLOW_EXPERIMENT_NAME"]

    return cfg


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    """Resolve PyTorch compute device safely."""
    pref = preferred.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available.")
    if pref == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS requested but no MPS device is available.")
    return torch.device(pref)
