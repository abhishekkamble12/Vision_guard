"""Model factory and canonical alias registry."""

from __future__ import annotations

import torch

from src.models.base import BaseFeatureExtractor
from src.models.dinov2 import DINOv2Extractor
from src.models.resnet import ResNet18Extractor
from src.models.vit import ViTB16Extractor

MODEL_ALIASES: dict[str, str] = {
    "resnet": "resnet18",
    "resnet18": "resnet18",
    "resnet-18": "resnet18",
    "vit": "vit_b16",
    "vit_b16": "vit_b16",
    "vit-b/16": "vit_b16",
    "vit_b_16": "vit_b16",
    "dinov2": "dinov2_vits14",
    "dinov2_vits14": "dinov2_vits14",
    "dinov2 vit-s/14": "dinov2_vits14",
}

CANONICAL_MODELS: tuple[str, ...] = ("resnet18", "vit_b16", "dinov2_vits14")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "resnet18": "ResNet-18",
    "vit_b16": "ViT-B/16",
    "dinov2_vits14": "DINOv2 ViT-S/14",
}

MODEL_SPECS: dict[str, dict[str, object]] = {
    "resnet18": {
        "display_name": "ResNet-18",
        "embed_dim": 384,
        "input_size": (128, 128),
        "grid_size": (16, 16),
    },
    "vit_b16": {
        "display_name": "ViT-B/16",
        "embed_dim": 768,
        "input_size": (224, 224),
        "grid_size": (14, 14),
    },
    "dinov2_vits14": {
        "display_name": "DINOv2 ViT-S/14",
        "embed_dim": 384,
        "input_size": (224, 224),
        "grid_size": (16, 16),
    },
}


def normalize_model_name(name: str) -> str:
    """Resolve user-facing or notebook model names to canonical keys."""
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(
            f"Unknown model '{name}'. Supported models: {', '.join(CANONICAL_MODELS)}"
        )
    return MODEL_ALIASES[key]


def create_extractor(
    name: str,
    pretrained: bool = True,
    device: torch.device | str = "cpu",
    input_size: tuple[int, int] | None = None,
) -> BaseFeatureExtractor:
    """Instantiate a feature extractor by canonical name or alias."""
    canonical = normalize_model_name(name)
    if canonical == "resnet18":
        return ResNet18Extractor(pretrained=pretrained, device=device, input_size=input_size)
    if canonical == "vit_b16":
        return ViTB16Extractor(pretrained=pretrained, device=device, input_size=input_size)
    if canonical == "dinov2_vits14":
        return DINOv2Extractor(pretrained=pretrained, device=device, input_size=input_size)
    raise ValueError(f"Unsupported model: {canonical}")
