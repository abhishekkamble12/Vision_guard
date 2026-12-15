"""Tests for memory bank, coreset, FAISS vs PyTorch equivalence, scoring, and heatmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.anomaly.coreset import subsample_memory_bank
from src.anomaly.faiss_index import FaissNearestNeighborIndex
from src.anomaly.heatmap import (
    normalize_heatmap,
    predict_binary_mask,
    render_heatmap_overlay,
    upsample_patch_scores,
)
from src.anomaly.memory_bank import (
    MemoryBankArtifact,
    MemoryBankMetadata,
    build_memory_bank,
    load_memory_bank,
    save_memory_bank,
)
from src.anomaly.scoring import AnomalyScorer, calibrate_threshold
from src.models.resnet import ResNet18Extractor


def test_faiss_flat_matches_pytorch_cdist() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    bank = torch.nn.functional.normalize(torch.randn(500, 384, generator=gen), p=2, dim=-1)
    queries = torch.nn.functional.normalize(torch.randn(3, 64, 384, generator=gen), p=2, dim=-1)

    torch_scorer = AnomalyScorer(bank, backend="torch", chunk_size=32)
    faiss_scorer = AnomalyScorer(bank, backend="faiss_flat")

    d_torch = torch_scorer.score_patches(queries)
    d_faiss = faiss_scorer.score_patches(queries)

    assert d_torch.shape == (3, 64)
    assert d_faiss.shape == (3, 64)
    assert torch.allclose(d_torch, d_faiss, atol=1e-5)


def test_faiss_ivf_and_hnsw_indices() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    bank = torch.nn.functional.normalize(torch.randn(200, 64, generator=gen), p=2, dim=-1)
    queries = bank[:10]

    for idx_type in ("faiss_ivf", "faiss_hnsw"):
        idx = FaissNearestNeighborIndex(embed_dim=64, index_type=idx_type, nlist=8, nprobe=8)
        idx.build(bank)
        dists, inds = idx.search(queries, k=1, return_euclidean=True)
        assert dists.shape == (10, 1)
        assert inds.shape == (10, 1)
        assert np.all(dists[:, 0] < 1e-4)


def test_coreset_and_random_subsampling() -> None:
    gen = torch.Generator(device="cpu").manual_seed(42)
    bank = torch.randn(200, 384, generator=gen)

    full = subsample_memory_bank(bank, ratio=1.0, method="full")
    assert full.shape == (200, 384)

    rnd = subsample_memory_bank(bank, ratio=0.25, method="random", seed=42)
    assert rnd.shape == (50, 384)

    core = subsample_memory_bank(bank, ratio=0.10, method="coreset", seed=42, proj_dim=64)
    assert core.shape == (20, 384)


def test_memory_bank_build_save_load_and_threshold(tmp_path: Path) -> None:
    ext = ResNet18Extractor(pretrained=False, device="cpu")
    x_train = torch.rand(4, 3, 128, 128)
    y_train = torch.zeros(4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=2, shuffle=False)

    bank, grid = build_memory_bank(ext, loader, sampling_method="coreset", ratio=0.5, seed=42)
    assert grid == (16, 16)
    assert bank.shape == (512, 384)

    scorer = AnomalyScorer(bank, backend="faiss_flat")
    val_scores, val_hmaps, timing = scorer.score_loader(ext, loader, output_size=(128, 128))
    assert val_scores.shape == (4,)
    assert val_hmaps.shape == (4, 128, 128)
    assert timing.total_ms >= 0.0

    thr = calibrate_threshold(val_scores, percentile=95.0)
    meta = MemoryBankMetadata(
        category="bottle",
        model_name="resnet18",
        embed_dim=384,
        num_patches=bank.shape[0],
        input_size=(128, 128),
        grid_size=grid,
        sampling_method="coreset",
        sampling_ratio=0.5,
        threshold=thr,
    )
    artifact = MemoryBankArtifact(embeddings=bank, metadata=meta)
    save_base = tmp_path / "bottle"
    save_memory_bank(artifact, save_base)

    loaded = load_memory_bank(save_base)
    assert torch.allclose(loaded.embeddings, bank)
    assert loaded.metadata.category == "bottle"
    assert loaded.metadata.threshold == thr
    ext.close()


def test_heatmap_upsampling_and_overlay() -> None:
    patch_scores = torch.linspace(0.0, 1.0, steps=16).reshape(1, 16)
    hmap = upsample_patch_scores(patch_scores, grid_size=(4, 4), output_size=(32, 32))
    assert hmap.shape == (1, 32, 32)
    norm = normalize_heatmap(hmap[0])
    assert norm.min() >= 0.0 and norm.max() <= 1.0 + 1e-6

    mask = predict_binary_mask(hmap[0], threshold=0.5)
    assert set(np.unique(mask).tolist()).issubset({0, 1})

    img_rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    overlay = render_heatmap_overlay(img_rgb, hmap[0])
    assert overlay.shape == (32, 32, 3)
    assert overlay.dtype == np.uint8
