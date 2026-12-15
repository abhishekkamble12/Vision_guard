"""DINOv2 ViT-S/14 spatial patch feature extractor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseFeatureExtractor


class DINOv2Extractor(BaseFeatureExtractor):
    """Extracts L2-normalized 384-d spatial patch tokens from pretrained DINOv2 ViT-S/14."""

    model_name = "dinov2_vits14"
    embed_dim = 384
    default_input_size = (224, 224)
    patch_size = 14

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str = "cpu",
        input_size: tuple[int, int] | None = None,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(device=device, input_size=input_size)
        if self.input_size[0] % self.patch_size != 0 or self.input_size[1] % self.patch_size != 0:
            raise ValueError(
                f"DINOv2 input_size dimensions must be divisible by {self.patch_size}, got {self.input_size}"
            )
        if backbone is not None:
            self.backbone = backbone.to(self.device).eval()
        else:
            self.backbone = (
                torch.hub.load(
                    "facebookresearch/dinov2",
                    "dinov2_vits14",
                    pretrained=pretrained,
                )
                .to(self.device)
                .eval()
            )
        for param in self.backbone.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def extract_patches(
        self, imgs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        self.backbone.eval()
        x = self.preprocess(imgs)
        # get_intermediate_layers returns spatial patch tokens without CLS token by default
        patches = self.backbone.get_intermediate_layers(x, n=1)[0]
        patches = F.normalize(patches, p=2, dim=-1)

        h_grid = self.input_size[0] // self.patch_size
        w_grid = self.input_size[1] // self.patch_size
        return patches, (h_grid, w_grid)
