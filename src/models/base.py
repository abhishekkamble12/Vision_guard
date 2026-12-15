"""Base interface for spatial patch feature extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from src.data.preprocessing import preprocess_batch_for_model


class BaseFeatureExtractor(nn.Module, ABC):
    """Abstract base class for VisionGuard spatial patch extractors."""

    model_name: str
    embed_dim: int
    default_input_size: tuple[int, int]

    def __init__(
        self,
        device: torch.device | str = "cpu",
        input_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.input_size = input_size or self.default_input_size

    def preprocess(self, imgs: torch.Tensor) -> torch.Tensor:
        """Resize (B, 3, H, W) tensor in [0, 1] to model input_size and ImageNet-normalize."""
        return preprocess_batch_for_model(
            imgs.to(self.device),
            target_size=self.input_size,
            normalize_imagenet=True,
        )

    @abstractmethod
    @torch.no_grad()
    def extract_patches(
        self, imgs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract L2-normalized spatial patch embeddings.

        Args:
            imgs: Tensor of shape (B, 3, H, W) in [0, 1].

        Returns:
            patches: L2-normalized tensor of shape (B, P, D).
            grid_size: Spatial grid dimensions (H_grid, W_grid) with H_grid * W_grid == P.
        """

    def forward(self, imgs: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        return self.extract_patches(imgs)
