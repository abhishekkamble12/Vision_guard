"""Benchmark PyTorch cdist vs FAISS indices (FlatL2, IVFFlat, HNSWFlat) and latency."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.anomaly.scoring import AnomalyScorer
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def benchmark_backends(
    bank_size: int = 10000,
    query_size: int = 1024,
    embed_dim: int = 384,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare exact PyTorch cdist against FAISS index variants on normalized vectors."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.nn.functional.normalize(
        torch.randn(bank_size, embed_dim, generator=gen), p=2, dim=-1
    )
    queries = torch.nn.functional.normalize(
        torch.randn(1, query_size, embed_dim, generator=gen), p=2, dim=-1
    )

    torch_scorer = AnomalyScorer(bank, backend="torch")
    ref_dists = torch_scorer.score_patches(queries).numpy().ravel()

    rows: list[dict[str, object]] = []
    for backend in AnomalyScorer.SUPPORTED_BACKENDS:
        t_build0 = time.perf_counter()
        scorer = AnomalyScorer(bank, backend=backend)
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        # Warmup
        _ = scorer.score_patches(queries)

        t0 = time.perf_counter()
        dists = scorer.score_patches(queries).numpy().ravel()
        search_ms = (time.perf_counter() - t0) * 1000.0

        max_abs_diff = float(np.max(np.abs(dists - ref_dists)))
        mean_abs_diff = float(np.mean(np.abs(dists - ref_dists)))
        rows.append(
            {
                "backend": backend,
                "bank_size": bank_size,
                "query_size": query_size,
                "embed_dim": embed_dim,
                "index_build_ms": round(build_ms, 2),
                "search_ms": round(search_ms, 2),
                "max_abs_diff_vs_torch": round(max_abs_diff, 6),
                "mean_abs_diff_vs_torch": round(mean_abs_diff, 6),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs FAISS nearest-neighbor search.")
    parser.add_argument("--bank-size", type=int, default=10000)
    parser.add_argument("--query-size", type=int, default=1024)
    parser.add_argument("--embed-dim", type=int, default=384)
    parser.add_argument("--output", type=str, default="results/faiss_benchmark.csv")
    args = parser.parse_args()

    df = benchmark_backends(
        bank_size=args.bank_size,
        query_size=args.query_size,
        embed_dim=args.embed_dim,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    logger.info("Saved FAISS benchmark to %s", out)


if __name__ == "__main__":
    main()
