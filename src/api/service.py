"""Model, memory bank, and inference lifecycle service for FastAPI."""

from __future__ import annotations

import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.anomaly.heatmap import (
    predict_binary_mask,
    render_colored_heatmap,
    render_heatmap_overlay,
    save_image_rgb,
)
from src.anomaly.memory_bank import MemoryBankArtifact, load_memory_bank
from src.anomaly.scoring import AnomalyScorer
from src.data.preprocessing import pil_to_tensor, validate_and_load_image
from src.db.models import InspectionRecord
from src.db.session import DatabaseManager
from src.models.base import BaseFeatureExtractor
from src.models.registry import (
    CANONICAL_MODELS,
    MODEL_SPECS,
    create_extractor,
    normalize_model_name,
)
from src.utils.config import MVTEC_CATEGORIES, get_device
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ResourceNotReadyError(KeyError):
    """Raised when a requested model/category memory bank is not available."""


class InferenceService:
    """Manages loaded feature extractors, memory banks, scorers, artifacts, and DB history."""

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        db_manager: DatabaseManager | None = None,
        device: str = "auto",
        pretrained: bool = True,
        preload_models: bool = False,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "./artifacts"))
        self.memory_banks_dir = self.artifacts_dir / "memory_banks"
        self.heatmaps_dir = self.artifacts_dir / "heatmaps"
        self.memory_banks_dir.mkdir(parents=True, exist_ok=True)
        self.heatmaps_dir.mkdir(parents=True, exist_ok=True)

        self.db = db_manager or DatabaseManager()
        self.db.init_db()

        self.device = get_device(device)
        self.pretrained = pretrained
        self._extractors: dict[str, BaseFeatureExtractor] = {}
        self._memory_banks: dict[tuple[str, str], MemoryBankArtifact] = {}
        self._scorers: dict[tuple[str, str, str], AnomalyScorer] = {}

        if preload_models:
            self.startup_load()

    def startup_load(self) -> None:
        """Load available memory banks and extractors once at service startup."""
        self.discover_and_load_memory_banks()
        for model_name in CANONICAL_MODELS:
            try:
                self.get_extractor(model_name)
            except Exception as exc:  # pragma: no cover - network/cache dependent
                logger.warning("Could not preload extractor '%s': %s", model_name, exc)

    def discover_and_load_memory_banks(self) -> dict[str, list[str]]:
        """Scan `artifacts/memory_banks/<model>/<category>.pt` and cache in memory."""
        available: dict[str, list[str]] = {m: [] for m in CANONICAL_MODELS}
        if not self.memory_banks_dir.is_dir():
            return available

        for model_dir in sorted(self.memory_banks_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            try:
                model_key = normalize_model_name(model_dir.name)
            except ValueError:
                continue
            for pt_file in sorted(model_dir.glob("*.pt")):
                category = pt_file.stem
                key = (model_key, category)
                if key not in self._memory_banks:
                    try:
                        self._memory_banks[key] = load_memory_bank(pt_file, map_location="cpu")
                    except Exception as exc:
                        logger.warning("Failed to load memory bank %s: %s", pt_file, exc)
                        continue
                if category not in available[model_key]:
                    available[model_key].append(category)

        for model_key, category in self._memory_banks:
            if model_key in available and category not in available[model_key]:
                available[model_key].append(category)
        return available

    def register_extractor(self, model_name: str, extractor: BaseFeatureExtractor) -> None:
        """Register an initialized feature extractor (useful for testing or custom weights)."""
        canonical = normalize_model_name(model_name)
        self._extractors[canonical] = extractor

    def register_memory_bank(
        self,
        model_name: str,
        category: str,
        artifact: MemoryBankArtifact,
        backend: str = "faiss_flat",
    ) -> None:
        """Register an in-memory normal feature bank and build its scorer."""
        canonical = normalize_model_name(model_name)
        self._memory_banks[(canonical, category)] = artifact
        self._scorers[(canonical, category, backend)] = AnomalyScorer(
            memory_bank=artifact.embeddings,
            backend=backend,
            device=self.device,
        )

    def get_extractor(self, model_name: str) -> BaseFeatureExtractor:
        canonical = normalize_model_name(model_name)
        if canonical not in self._extractors:
            self._extractors[canonical] = create_extractor(
                canonical,
                pretrained=self.pretrained,
                device=self.device,
            )
        return self._extractors[canonical]

    def get_memory_bank(self, model_name: str, category: str) -> MemoryBankArtifact:
        canonical = normalize_model_name(model_name)
        key = (canonical, category)
        if key not in self._memory_banks:
            candidate = self.memory_banks_dir / canonical / f"{category}.pt"
            if candidate.is_file():
                self._memory_banks[key] = load_memory_bank(candidate, map_location="cpu")
            else:
                raise ResourceNotReadyError(
                    f"No memory bank found for model='{canonical}', category='{category}'. "
                    f"Run scripts/train_memory_bank.py first or place artifacts at {candidate}."
                )
        return self._memory_banks[key]

    def get_scorer(
        self, model_name: str, category: str, backend: str = "faiss_flat"
    ) -> tuple[AnomalyScorer, MemoryBankArtifact]:
        canonical = normalize_model_name(model_name)
        backend_key = backend.lower()
        artifact = self.get_memory_bank(canonical, category)
        s_key = (canonical, category, backend_key)
        if s_key not in self._scorers:
            self._scorers[s_key] = AnomalyScorer(
                memory_bank=artifact.embeddings,
                backend=backend_key,
                device=self.device,
            )
        return self._scorers[s_key], artifact

    def available_memory_banks(self) -> dict[str, list[str]]:
        return self.discover_and_load_memory_banks()

    def loaded_models(self) -> list[str]:
        return sorted(self._extractors.keys())

    def inspect_image(
        self,
        image_bytes: bytes,
        filename: str,
        category: str,
        model_name: str,
        backend: str = "faiss_flat",
    ) -> InspectionRecord:
        """Validate, preprocess, score, visualize, and persist one inspection."""
        t_start = time.perf_counter()
        pil_img = validate_and_load_image(image_bytes, filename=filename)

        canonical_model = normalize_model_name(model_name)
        extractor = self.get_extractor(canonical_model)
        scorer, artifact = self.get_scorer(canonical_model, category, backend=backend)

        img_tensor = pil_to_tensor(pil_img, target_size=extractor.input_size).unsqueeze(0)
        scores, heatmaps, _ = scorer.score_batch(
            extractor, img_tensor, output_size=extractor.input_size
        )

        anomaly_score = float(scores[0])
        heatmap = heatmaps[0]
        threshold = float(
            artifact.metadata.threshold if artifact.metadata.threshold is not None else 0.5
        )
        prediction = "anomaly" if anomaly_score >= threshold else "normal"

        inspection_id = f"insp_{uuid.uuid4().hex[:10]}"
        orig_rgb = np.asarray(
            pil_img.resize((extractor.input_size[1], extractor.input_size[0])),
            dtype=np.uint8,
        )
        colored_hmap = render_colored_heatmap(heatmap)
        overlay = render_heatmap_overlay(orig_rgb, heatmap, alpha=0.45)
        pred_mask = predict_binary_mask(heatmap, threshold) * 255
        pred_mask_rgb = np.stack([pred_mask, pred_mask, pred_mask], axis=-1).astype(np.uint8)

        orig_name = f"{inspection_id}_original.png"
        hmap_name = f"{inspection_id}_heatmap.png"
        overlay_name = f"{inspection_id}_overlay.png"
        mask_name = f"{inspection_id}_mask.png"

        save_image_rgb(orig_rgb, self.heatmaps_dir / orig_name)
        save_image_rgb(colored_hmap, self.heatmaps_dir / hmap_name)
        save_image_rgb(overlay, self.heatmaps_dir / overlay_name)
        save_image_rgb(pred_mask_rgb, self.heatmaps_dir / mask_name)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        record = InspectionRecord(
            inspection_id=inspection_id,
            filename=filename or "upload.png",
            category=category,
            model=canonical_model,
            backend=backend.lower(),
            prediction=prediction,
            anomaly_score=round(anomaly_score, 6),
            threshold=round(threshold, 6),
            processing_time_ms=elapsed_ms,
            heatmap_url=f"/artifacts/{hmap_name}",
            overlay_url=f"/artifacts/{overlay_name}",
            mask_url=f"/artifacts/{mask_name}",
            original_url=f"/artifacts/{orig_name}",
            created_at=datetime.now(UTC),
        )
        return self.db.save_inspection(record)

    @staticmethod
    def get_model_catalog(available_banks: dict[str, list[str]]) -> list[dict[str, object]]:
        items = []
        for key in CANONICAL_MODELS:
            spec = MODEL_SPECS[key]
            items.append(
                {
                    "name": key,
                    "display_name": spec["display_name"],
                    "embed_dim": spec["embed_dim"],
                    "input_size": spec["input_size"],
                    "grid_size": spec["grid_size"],
                    "available_categories": available_banks.get(key, []),
                }
            )
        return items

    @staticmethod
    def supported_categories() -> list[str]:
        return list(MVTEC_CATEGORIES)

    @staticmethod
    def supported_backends() -> list[str]:
        return list(AnomalyScorer.SUPPORTED_BACKENDS)
