"""Tests for ResNet18, ViT-B/16, and DINOv2 feature extractors and registry."""

from __future__ import annotations

import pytest
import torch

from src.models.dinov2 import DINOv2Extractor
from src.models.registry import create_extractor, normalize_model_name
from src.models.resnet import ResNet18Extractor
from src.models.vit import ViTB16Extractor
from tests.conftest import DummyDINOv2Backbone


def test_model_name_normalization() -> None:
    assert normalize_model_name("ResNet-18") == "resnet18"
    assert normalize_model_name("ViT-B/16") == "vit_b16"
    assert normalize_model_name("DINOv2 ViT-S/14") == "dinov2_vits14"
    with pytest.raises(ValueError):
        normalize_model_name("unknown_arch")


def test_resnet18_extractor_shapes_and_l2_norm() -> None:
    ext = ResNet18Extractor(pretrained=False, device="cpu")
    x = torch.rand(2, 3, 128, 128)
    patches, grid = ext.extract_patches(x)
    assert patches.shape == (2, 256, 384)
    assert grid == (16, 16)
    norms = torch.linalg.norm(patches, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert not ext.backbone.training
    ext.close()


def test_vit_b16_extractor_excludes_cls_and_l2_norm() -> None:
    ext = ViTB16Extractor(pretrained=False, device="cpu")
    x = torch.rand(2, 3, 128, 128)  # Resizes internally 128x128 -> 224x224
    patches, grid = ext.extract_patches(x)
    assert patches.shape == (2, 196, 768)
    assert grid == (14, 14)
    norms = torch.linalg.norm(patches, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert not ext.backbone.training


def test_dinov2_extractor_shapes_and_registry() -> None:
    ext = DINOv2Extractor(pretrained=False, device="cpu", backbone=DummyDINOv2Backbone())
    x = torch.rand(2, 3, 128, 128)
    patches, grid = ext.extract_patches(x)
    assert patches.shape == (2, 256, 384)
    assert grid == (16, 16)
    norms = torch.linalg.norm(patches, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    with pytest.raises(ValueError):
        DINOv2Extractor(pretrained=False, input_size=(128, 128), backbone=DummyDINOv2Backbone())

    via_reg = create_extractor("resnet18", pretrained=False, device="cpu")
    assert isinstance(via_reg, ResNet18Extractor)
