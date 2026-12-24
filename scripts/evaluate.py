"""End-to-end multi-category evaluation: image/pixel metrics, coreset, robustness, failure analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.anomaly.memory_bank import build_memory_bank, memory_size_mb
from src.anomaly.scoring import AnomalyScorer, calibrate_threshold
from src.data.dataset import MVTecDatasetLoader, discover_categories
from src.evaluation.failure_analysis import analyze_failures
from src.evaluation.image_metrics import compute_image_metrics
from src.evaluation.pixel_metrics import calibrate_pixel_threshold, compute_pixel_metrics
from src.evaluation.robustness import evaluate_robustness
from src.models.registry import CANONICAL_MODELS, create_extractor, normalize_model_name
from src.tracking.mlflow_logger import MLflowTracker
from src.utils.config import get_device, load_config, set_seed
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VisionGuard across categories and models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--backend", choices=list(AnomalyScorer.SUPPORTED_BACKENDS), default="faiss_flat")
    parser.add_argument("--run-coreset-ablation", action="store_true")
    parser.add_argument("--run-robustness", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config if Path(args.config).is_file() else None)
    set_seed(cfg.seed)

    data_dir = args.data_dir or cfg.data.base_dir
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(cfg.model.device)

    available = discover_categories(data_dir)
    categories = args.categories or [c for c in cfg.data.categories if c in available] or available
    if not categories:
        raise FileNotFoundError(f"No MVTec categories found under '{data_dir}'.")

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

    eval_rows: list[dict[str, object]] = []
    coreset_rows: list[dict[str, object]] = []
    robustness_rows: list[dict[str, object]] = []

    for model_name in models_to_run:
        extractor = create_extractor(
            model_name, pretrained=not args.no_pretrained, device=device
        )
        loader = MVTecDatasetLoader(base_dir=data_dir, img_size=extractor.input_size)

        for category in categories:
            logger.info("Evaluating model=%s category=%s", model_name, category)
            split = loader.load_splits(category, val_split=cfg.data.val_split, seed=cfg.seed)
            tensors = split.to_tensors(batch_size=cfg.data.batch_size)

            full_bank, _ = build_memory_bank(
                extractor, tensors["train_loader"], sampling_method="full", ratio=1.0, seed=cfg.seed
            )
            scorer = AnomalyScorer(full_bank, backend=args.backend, device=device)

            val_scores, val_hmaps, _ = scorer.score_loader(
                extractor, tensors["val_loader"], output_size=extractor.input_size
            )
            img_thr = calibrate_threshold(val_scores, cfg.scoring.threshold_percentile)
            px_thr = calibrate_pixel_threshold(val_hmaps, percentile=99.0)

            test_scores, test_hmaps, timing = scorer.score_loader(
                extractor,
                tensors["test_loader"],
                output_size=extractor.input_size,
                warmup_batches=1,
            )

            img_metrics = compute_image_metrics(split.y_test, test_scores, threshold=img_thr)
            px_metrics = compute_pixel_metrics(split.masks_test, test_hmaps, threshold=px_thr)

            row = {
                "category": category,
                "model": model_name,
                "backend": args.backend,
                "memory_bank_patches": int(full_bank.shape[0]),
                "memory_mb": round(memory_size_mb(full_bank), 2),
                "feature_ms": round(timing.feature_extraction_ms, 2),
                "nn_ms": round(timing.nn_search_ms, 2),
                "latency_ms": round(timing.total_ms, 2),
                **img_metrics,
                **px_metrics,
            }
            eval_rows.append(row)

            fail_dir = results_dir / "failure_analysis" / model_name / category
            analyze_failures(
                images=split.X_test,
                y_true=split.y_test,
                scores=test_scores,
                heatmaps=test_hmaps,
                threshold=img_thr,
                masks_gt=split.masks_test,
                pixel_threshold=px_thr,
                defect_types=split.test_defect_types,
                image_paths=split.test_paths,
                output_dir=fail_dir,
            )

            tracker.log_experiment(
                run_name=f"eval_{model_name}_{category}",
                params={
                    "model": model_name,
                    "category": category,
                    "input_size": extractor.input_size,
                    "memory_bank_size": int(full_bank.shape[0]),
                    "sampling_method": "full",
                    "distance_backend": args.backend,
                },
                metrics={
                    "image_auroc": img_metrics["image_auroc"],
                    "image_f1": img_metrics["image_f1"],
                    "pixel_auroc": px_metrics["pixel_auroc"],
                    "aupro": px_metrics["aupro"],
                    "pixel_f1": px_metrics["pixel_f1"],
                    "pixel_iou": px_metrics["pixel_iou"],
                    "latency_ms": timing.total_ms,
                    "memory_mb": memory_size_mb(full_bank),
                },
            )

            if args.run_coreset_ablation:
                for method, ratio in [
                    ("full", 1.0),
                    ("coreset", 0.5),
                    ("coreset", 0.25),
                    ("coreset", 0.1),
                    ("coreset", 0.05),
                    ("random", 0.25),
                    ("random", 0.1),
                ]:
                    sub_bank, _ = build_memory_bank(
                        extractor,
                        tensors["train_loader"],
                        sampling_method=method,
                        ratio=ratio,
                        seed=cfg.seed,
                    )
                    sub_scorer = AnomalyScorer(sub_bank, backend=args.backend, device=device)
                    sub_val_s, sub_val_h, _ = sub_scorer.score_loader(
                        extractor, tensors["val_loader"], output_size=extractor.input_size
                    )
                    sub_thr = calibrate_threshold(sub_val_s, cfg.scoring.threshold_percentile)
                    sub_px_thr = calibrate_pixel_threshold(sub_val_h, percentile=99.0)
                    sub_test_s, sub_test_h, sub_t = sub_scorer.score_loader(
                        extractor, tensors["test_loader"], output_size=extractor.input_size
                    )
                    sub_img_m = compute_image_metrics(split.y_test, sub_test_s, sub_thr)
                    sub_px_m = compute_pixel_metrics(split.masks_test, sub_test_h, sub_px_thr)
                    coreset_rows.append(
                        {
                            "category": category,
                            "model": model_name,
                            "sampling_method": method,
                            "ratio": ratio,
                            "patches": int(sub_bank.shape[0]),
                            "memory_mb": round(memory_size_mb(sub_bank), 2),
                            "latency_ms": round(sub_t.total_ms, 2),
                            "image_auroc": sub_img_m["image_auroc"],
                            "pixel_auroc": sub_px_m["pixel_auroc"],
                            "aupro": sub_px_m["aupro"],
                        }
                    )

            if args.run_robustness:
                sub_bank, _ = build_memory_bank(
                    extractor,
                    tensors["train_loader"],
                    sampling_method="random",
                    ratio=0.25,
                    seed=cfg.seed,
                )
                sub_scorer = AnomalyScorer(sub_bank, backend=args.backend, device=device)
                sub_val_s, sub_val_h, _ = sub_scorer.score_loader(
                    extractor, tensors["val_loader"], output_size=extractor.input_size
                )
                rob = evaluate_robustness(
                    extractor=extractor,
                    scorer=sub_scorer,
                    x_test=tensors["X_test_tensor"],
                    y_test=split.y_test,
                    threshold=calibrate_threshold(sub_val_s, cfg.scoring.threshold_percentile),
                    masks_test=split.masks_test,
                    pixel_threshold=calibrate_pixel_threshold(sub_val_h, percentile=99.0),
                    seed=cfg.seed,
                    batch_size=cfg.data.batch_size,
                )
                for r in rob:
                    r["category"] = category
                robustness_rows.extend(rob)

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(results_dir / "multicategory_results.csv", index=False)
    if not eval_df.empty:
        summary_df = (
            eval_df.groupby("model", as_index=False)[
                ["image_auroc", "pixel_auroc", "aupro", "pixel_f1", "pixel_iou", "latency_ms", "memory_mb"]
            ]
            .mean(numeric_only=True)
        )
        summary_df.to_csv(results_dir / "model_comparison.csv", index=False)

    if coreset_rows:
        pd.DataFrame(coreset_rows).to_csv(results_dir / "memory_bank_experiments.csv", index=False)
    if robustness_rows:
        pd.DataFrame(robustness_rows).to_csv(results_dir / "robustness_results.csv", index=False)

    logger.info("Evaluation complete. Results saved under %s", results_dir)


if __name__ == "__main__":
    main()
