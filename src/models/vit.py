"""ViT-B/16 spatial patch feature extractor."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision.models as models

from src.models.base import BaseFeatureExtractor


class ViTB16Extractor(BaseFeatureExtractor):
    """Extracts L2-normalized 768-d spatial patch tokens from ViT-B/16 (CLS token excluded)."""

    model_name = "vit_b16"
    embed_dim = 768
    default_input_size = (224, 224)
    patch_size = 16

    def __init__(
        self,
        pretrained: bool = True,
        device: torch.device | str = "cpu",
        input_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(device=device, input_size=input_size)
        if self.input_size != (224, 224):
            raise ValueError(
                f"ViTB16Extractor requires input_size=(224, 224) for fixed positional embeddings, got {self.input_size}"
            )
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        self.backbone = models.vit_b_16(weights=weights).to(self.device).eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def extract_patches(
        self, imgs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        self.backbone.eval()
        x = self.preprocess(imgs)
        tokens = self.backbone._process_input(x)  # (B, 196, 768)
        cls_token = self.backbone.class_token.expand(tokens.shape[0], -1, -1)
        encoded = self.backbone.encoder(torch.cat([cls_token, tokens], dim=1))
        patches = encoded[:, 1:, :]  # Exclude CLS token -> (B, 196, 768)
        patches = F.normalize(patches, p=2, dim=-1)

        h_grid = self.input_size[0] // self.patch_size
        w_grid = self.input_size[1] // self.patch_size
        return patches, (h_grid, w_grid)
