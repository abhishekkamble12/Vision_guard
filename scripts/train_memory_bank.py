"""Build and persist normal feature memory banks with validation-only threshold calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly.memory_bank import (
    MemoryBankArtifact,
    MemoryBankMetadata,
    build_memory_bank,
    save_memory_bank,
)
from src.anomaly.scoring import AnomalyScorer, calibrate_threshold
from src.data.dataset import MVTecDatasetLoader, discover_categories
from src.evaluation.pixel_metrics import calibrate_pixel_threshold
from src.models.registry import CANONICAL_MODELS, create_extractor, normalize_model_name
from src.tracking.mlflow_logger import MLflowTracker
from src.utils.config import get_device, load_config, set_seed
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VisionGuard normal memory banks.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["resnet18"])
    parser.add_argument("--sampling-method", choices=["full", "random", "coreset"], default=None)
    parser.add_argument("--ratio", type=float, default=None)
    parser.add_argument("--backend", choices=list(AnomalyScorer.SUPPORTED_BACKENDS), default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config if Path(args.config).is_file() else None)
    set_seed(cfg.seed)

    data_dir = args.data_dir or cfg.data.base_dir
    sampling_method = args.sampling_method or cfg.memory_bank.sampling_method
    ratio = args.ratio if args.ratio is not None else cfg.memory_bank.ratio
    backend = args.backend or cfg.scoring.backend
    device = get_device(cfg.model.device)

    available_cats = discover_categories(data_dir)
    if args.categories:
        categories = args.categories
    elif available_cats:
        categories = [c for c in cfg.data.categories if c in available_cats] or available_cats
    else:
        raise FileNotFoundError(
            f"No MVTec AD categories found under '{data_dir}'. "
            "Download MVTec AD and pass --data-dir."
        )

    models_to_run = (
        list(CANONICAL_MODELS)
        if "all" in [m.lower() for m in args.models]
        else [normalize_model_name(m) for m in args.models]
    )

    tracker = MLflowTracker(
        tracking_uri=cfg.tracking.tracking_uri,
        experiment_name=cfg.tracking.experiment_name,
        enabled=(cfg.tracking.enabled and not args.no_mlflow),
    )

    for model_name in models_to_run:
        extractor = create_extractor(
            model_name,
            pretrained=not args.no_pretrained,
            device=device,
        )
        loader = MVTecDatasetLoader(base_dir=data_dir, img_size=extractor.input_size)

        for category in categories:
            logger.info("Building memory bank: model=%s category=%s", model_name, category)
            split = loader.load_splits(category, val_split=cfg.data.val_split, seed=cfg.seed)
            tensors = split.to_tensors(batch_size=cfg.data.batch_size)

            bank, grid_size = build_memory_bank(
                extractor=extractor,
                train_loader=tensors["train_loader"],
                sampling_method=sampling_method,
                ratio=ratio,
                seed=cfg.seed,
                proj_dim=cfg.memory_bank.coreset_proj_dim,
            )

            scorer = AnomalyScorer(memory_bank=bank, backend=backend, device=device)
            val_scores, val_hmaps, _ = scorer.score_loader(
                extractor, tensors["val_loader"], output_size=extractor.input_size
            )
            img_threshold = calibrate_threshold(
                val_scores, percentile=cfg.scoring.threshold_percentile
            )
            px_threshold = calibrate_pixel_threshold(val_hmaps, percentile=99.0)

            meta = MemoryBankMetadata(
                category=category,
                model_name=model_name,
                embed_dim=int(bank.shape[1]),
                num_patches=int(bank.shape[0]),
                input_size=extractor.input_size,
                grid_size=grid_size,
                sampling_method=sampling_method,
                sampling_ratio=float(ratio),
                seed=cfg.seed,
                threshold=img_threshold,
                threshold_percentile=cfg.scoring.threshold_percentile,
                extra={"pixel_threshold_val_p99": px_threshold},
            )
            artifact = MemoryBankArtifact(embeddings=bank, metadata=meta)
            out_base = Path(args.artifacts_dir) / "memory_banks" / model_name / category
            pt_path, json_path = save_memory_bank(artifact, out_base)

            tracker.log_experiment(
                run_name=f"train_{model_name}_{category}",
                params={
                    "model": model_name,
                    "category": category,
                    "input_size": extractor.input_size,
                    "embed_dim": meta.embed_dim,
                    "memory_bank_size": meta.num_patches,
                    "sampling_method": sampling_method,
                    "sampling_ratio": ratio,
                    "distance_backend": backend,
                },
                metrics={
                    "memory_mb": meta.memory_mb,
                    "val_threshold": img_threshold,
                    "val_pixel_threshold": px_threshold,
                },
                artifact_paths=[json_path],
            )
            logger.info(
                "Saved %s (%d patches, %.2f MB, val_thr=%.4f)",
                pt_path,
                meta.num_patches,
                meta.memory_mb,
                img_threshold,
            )


if __name__ == "__main__":
    main()
