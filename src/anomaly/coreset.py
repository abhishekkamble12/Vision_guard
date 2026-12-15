"""Memory-bank subsampling and greedy farthest-point coreset selection."""

from __future__ import annotations

import torch


def greedy_coreset_indices(
    embeddings: torch.Tensor,
    target_count: int,
    seed: int = 42,
    proj_dim: int | None = 128,
) -> torch.Tensor:
    """Select representative patch indices via greedy k-center / farthest-point sampling.

    Args:
        embeddings: Float tensor of shape (N, D).
        target_count: Number of points to select (1 <= target_count <= N).
        seed: Random seed for initial point and optional Gaussian random projection.
        proj_dim: If set and D > proj_dim, project to proj_dim for fast distance updates.

    Returns:
        1D int64 tensor of selected indices of shape (target_count,).
    """
    n, d = embeddings.shape
    if target_count <= 0:
        raise ValueError(f"target_count must be positive, got {target_count}")
    if target_count >= n:
        return torch.arange(n, dtype=torch.long)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    work = embeddings.detach().to(dtype=torch.float32, device="cpu")
    if proj_dim is not None and d > proj_dim:
        proj = torch.randn(d, proj_dim, generator=gen, dtype=torch.float32) / (proj_dim**0.5)
        work = work @ proj

    start_idx = int(torch.randint(0, n, (1,), generator=gen).item())
    selected = [start_idx]

    # Maintain running minimum squared distance from every point to the selected set
    anchor = work[start_idx : start_idx + 1]
    min_sq_dists = torch.sum((work - anchor) ** 2, dim=1)
    min_sq_dists[start_idx] = -1.0

    for _ in range(1, target_count):
        next_idx = int(torch.argmax(min_sq_dists).item())
        selected.append(next_idx)
        anchor = work[next_idx : next_idx + 1]
        sq_dists = torch.sum((work - anchor) ** 2, dim=1)
        min_sq_dists = torch.minimum(min_sq_dists, sq_dists)
        min_sq_dists[next_idx] = -1.0

    return torch.tensor(selected, dtype=torch.long)


def subsample_memory_bank(
    embeddings: torch.Tensor,
    ratio: float = 1.0,
    method: str = "full",
    seed: int = 42,
    proj_dim: int | None = 128,
) -> torch.Tensor:
    """Subsample a normal feature memory bank using full, random, or coreset selection."""
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")

    method_norm = method.strip().lower()
    n = embeddings.shape[0]
    if method_norm == "full" or ratio >= 1.0:
        return embeddings

    target_count = max(1, int(round(n * ratio)))
    if target_count >= n:
        return embeddings

    if method_norm == "random":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n, generator=gen)[:target_count]
        return embeddings[perm.to(embeddings.device)]

    if method_norm == "coreset":
        idx = greedy_coreset_indices(
            embeddings=embeddings,
            target_count=target_count,
            seed=seed,
            proj_dim=proj_dim,
        )
        return embeddings[idx.to(embeddings.device)]

    raise ValueError(
        f"Unsupported sampling method '{method}'. Choose from: full, random, coreset."
    )
