"""ResNet-18 multi-layer spatial patch feature extractor."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision.models as models

from src.models.base import BaseFeatureExtractor


class ResNet18Extractor(BaseFeatureExtractor):
    """Extracts L2-normalized 384-d patch descriptors by combining ResNet18 layer2 + layer3."""

    model_name = "resnet18"
    embed_dim = 384
    default_input_size = (128, 128)

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str = "cpu",
        input_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(device=device, input_size=input_size)
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights).to(self.device).eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self._features: dict[str, torch.Tensor] = {}
        self._hooks = [
            self.backbone.layer2.register_forward_hook(self._make_hook("l2")),
            self.backbone.layer3.register_forward_hook(self._make_hook("l3")),
        ]

    def _make_hook(self, key: str):
        def _hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._features[key] = output

        return _hook

    def close(self) -> None:
        """Remove registered forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def extract_patches(
        self, imgs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        self.backbone.eval()
        self._features.clear()
        x = self.preprocess(imgs)
        _ = self.backbone(x)

        f2 = self._features["l2"]  # (B, 128, H/8, W/8) -> (B, 128, 16, 16) at 128x128
        f3 = F.interpolate(
            self._features["l3"],
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )  # (B, 256, 16, 16)
        feat_map = torch.cat([f2, f3], dim=1)  # (B, 384, 16, 16)
        self._features.clear()

        b, c, h_grid, w_grid = feat_map.shape
        patches = feat_map.permute(0, 2, 3, 1).reshape(b, h_grid * w_grid, c)
        patches = F.normalize(patches, p=2, dim=-1)
        return patches, (h_grid, w_grid)
