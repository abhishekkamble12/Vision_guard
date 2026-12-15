"""Feature extractor architectures and registry."""

from src.models.base import BaseFeatureExtractor
from src.models.dinov2 import DINOv2Extractor
from src.models.registry import (
    CANONICAL_MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_SPECS,
    create_extractor,
    normalize_model_name,
)
from src.models.resnet import ResNet18Extractor
from src.models.vit import ViTB16Extractor

__all__ = [
    "BaseFeatureExtractor",
    "ResNet18Extractor",
    "ViTB16Extractor",
    "DINOv2Extractor",
    "CANONICAL_MODELS",
    "MODEL_DISPLAY_NAMES",
    "MODEL_SPECS",
    "create_extractor",
    "normalize_model_name",
]
