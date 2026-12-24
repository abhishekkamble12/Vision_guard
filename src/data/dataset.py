"""MVTec AD dataset discovery, splitting, and mask loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import resize_mask_nearest

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def discover_categories(base_dir: Path | str) -> list[str]:
    """Return sorted MVTec AD category names under base_dir."""
    root = Path(base_dir)
    if not root.exists():
        return []
    categories = [
        p.name
        for p in root.iterdir()
        if p.is_dir() and (p / "train").is_dir() and (p / "test").is_dir()
    ]
    return sorted(categories)


@dataclass
class MVTecSplit:
    """Container for train/val/test images, labels, and ground-truth masks."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    masks_test: np.ndarray

    def to_tensors(self, batch_size: int = 32) -> dict[str, object]:
        """Convert numpy NHWC [0, 1] arrays to NCHW float32 tensors and DataLoaders."""
        x_train_t = torch.from_numpy(self.X_train).permute(0, 3, 1, 2).contiguous().to(torch.float32)
        x_val_t = torch.from_numpy(self.X_val).permute(0, 3, 1, 2).contiguous().to(torch.float32)
        x_test_t = torch.from_numpy(self.X_test).permute(0, 3, 1, 2).contiguous().to(torch.float32)
        y_test_t = torch.from_numpy(self.y_test).to(torch.long)

        return {
            "X_train_tensor": x_train_t,
            "X_val_tensor": x_val_t,
            "X_test_tensor": x_test_t,
            "y_test_tensor": y_test_t,
            "train_loader": DataLoader(TensorDataset(x_train_t), batch_size=batch_size, shuffle=False),
            "val_loader": DataLoader(TensorDataset(x_val_t), batch_size=batch_size, shuffle=False),
            "test_loader": DataLoader(TensorDataset(x_test_t, y_test_t), batch_size=batch_size, shuffle=False),
        }


class MVTecDatasetLoader:
    """Loads normal train/val splits and labeled test images + masks for an MVTec AD category."""

    def __init__(self, base_dir: Path | str, img_size: tuple[int, int] = (128, 128)) -> None:
        self.base_dir = Path(base_dir)
        self.img_size = img_size

    def _load_rgb(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            rgb = img.convert("RGB").resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
            return np.asarray(rgb, dtype=np.float32) / 255.0

    def load_splits(self, category: str, val_split: float = 0.2, seed: int = 42) -> MVTecSplit:
        """Load train/val normal splits and test images with binary ground-truth masks."""
        cat_dir = self.base_dir / category
        train_good_dir = cat_dir / "train" / "good"
        train_paths = sorted(
            p for p in train_good_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        normal_imgs = np.stack([self._load_rgb(p) for p in train_paths], axis=0)

        X_train, X_val = train_test_split(normal_imgs, test_size=val_split, random_state=seed, shuffle=True)
        y_train = np.zeros(len(X_train), dtype=np.int64)
        y_val = np.zeros(len(X_val), dtype=np.int64)

        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        X_test_list: list[np.ndarray] = []
        y_test_list: list[int] = []
        masks_list: list[np.ndarray] = []

        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            is_good = defect_dir.name == "good"
            for img_path in sorted(p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                X_test_list.append(self._load_rgb(img_path))
                if is_good:
                    y_test_list.append(0)
                    masks_list.append(np.zeros(self.img_size, dtype=np.uint8))
                else:
                    y_test_list.append(1)
                    mask_path = gt_dir / defect_dir.name / f"{img_path.stem}_mask.png"
                    if not mask_path.exists():
                        mask_path = gt_dir / defect_dir.name / f"{img_path.stem}.png"
                    if mask_path.exists():
                        with Image.open(mask_path) as m_img:
                            masks_list.append(resize_mask_nearest(m_img, self.img_size))
                    else:
                        masks_list.append(np.zeros(self.img_size, dtype=np.uint8))

        return MVTecSplit(
            X_train=X_train,
            X_val=X_val,
            X_test=np.stack(X_test_list, axis=0),
            y_train=y_train,
            y_val=y_val,
            y_test=np.array(y_test_list, dtype=np.int64),
            masks_test=np.stack(masks_list, axis=0),
        )
