# ==============================================================================
# utils/data_loader.py — Dataset Loading, Splitting & Augmentation
# ==============================================================================
# Handles loading face mask images from disk, applying train/val/test splits,
# building augmentation pipelines, and creating PyTorch DataLoaders.
#
# Expected dataset structure (after downloading from Kaggle):
#   data/
#     with_mask/        ← images of faces wearing masks
#     without_mask/     ← images of faces without masks
# ==============================================================================

import os
import random
from typing import Tuple, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# Import project configuration
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ──────────────────────────────────────────────────────────────────────────────
# Custom Dataset
# ──────────────────────────────────────────────────────────────────────────────

class MaskDataset(Dataset):
    """
    PyTorch Dataset for face mask classification.

    Reads images from two subdirectories:
      - 'with_mask/'     → label 0 (Mask)
      - 'without_mask/'  → label 1 (No Mask)

    Each sample is returned as (image_tensor, label).
    """

    # Map folder names to integer labels (must match config.CLASS_NAMES order)
    LABEL_MAP = {"with_mask": 0, "without_mask": 1}
    # Supported image extensions
    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, data_dir: str, transform: transforms.Compose = None):
        """
        Args:
            data_dir:  Root directory containing 'with_mask/' and 'without_mask/' folders.
            transform: torchvision transforms to apply to each image.
        """
        self.data_dir = data_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []   # (image_path, label)

        # Scan both class directories and collect image paths
        for class_name, label in self.LABEL_MAP.items():
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"[WARNING] Directory not found: {class_dir}")
                continue
            for fname in os.listdir(class_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in self.VALID_EXTENSIONS:
                    self.samples.append((os.path.join(class_dir, fname), label))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No images found in {data_dir}. Expected subdirectories: "
                f"{list(self.LABEL_MAP.keys())}"
            )

        # Shuffle for reproducibility with a fixed seed
        random.seed(42)
        random.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        # Open image and convert to RGB (some images may be grayscale or RGBA)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    @property
    def labels(self) -> List[int]:
        """Return all labels for stratified splitting."""
        return [label for _, label in self.samples]


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation Pipelines
# ──────────────────────────────────────────────────────────────────────────────

def get_train_transforms(img_size: int = None) -> transforms.Compose:
    """
    Training augmentation pipeline:
      - Random resized crop (scale 0.8–1.0) to introduce scale variation
      - Random horizontal flip for left-right invariance
      - Random rotation (±15°) for orientation robustness
      - Color jitter for lighting variation
      - Normalize to ImageNet statistics (required for pre-trained MobileNetV2)
    """
    if img_size is None:
        img_size = config.CLASSIFIER_IMG_SIZE

    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_eval_transforms(img_size: int = None) -> transforms.Compose:
    """
    Validation / test transform — no augmentation, just resize + normalize.
    """
    if img_size is None:
        img_size = config.CLASSIFIER_IMG_SIZE

    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader Factory
# ──────────────────────────────────────────────────────────────────────────────

def get_data_loaders(
    data_dir: str = None,
    batch_size: int = None,
    val_split: float = None,
    test_split: float = None,
    num_workers: int = None,
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test DataLoaders with stratified splits.

    Args:
        data_dir:    Path to dataset root (default: config.DATA_DIR).
        batch_size:  Batch size (default: config.TRAIN_BATCH_SIZE).
        val_split:   Fraction for validation (default: config.TRAIN_VAL_SPLIT).
        test_split:  Fraction for test (default: config.TRAIN_TEST_SPLIT).
        num_workers:  DataLoader workers (default: config.NUM_WORKERS).

    Returns:
        Dict with keys 'train', 'val', 'test', each mapping to a DataLoader.
    """
    data_dir = data_dir or config.DATA_DIR
    batch_size = batch_size or config.TRAIN_BATCH_SIZE
    val_split = val_split if val_split is not None else config.TRAIN_VAL_SPLIT
    test_split = test_split if test_split is not None else config.TRAIN_TEST_SPLIT
    num_workers = num_workers if num_workers is not None else config.NUM_WORKERS

    # ── 1. Load full dataset with evaluation transforms (we'll override for train) ──
    full_dataset = MaskDataset(data_dir, transform=None)
    all_labels = full_dataset.labels
    indices = list(range(len(full_dataset)))

    # ── 2. Stratified split: first separate out test set ──
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_split, stratify=all_labels, random_state=42
    )

    # ── 3. From remaining, split into train and validation ──
    train_val_labels = [all_labels[i] for i in train_val_idx]
    relative_val_split = val_split / (1.0 - test_split)  # adjust ratio
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=relative_val_split,
        stratify=train_val_labels, random_state=42
    )

    print(f"[DATA] Dataset split — Train: {len(train_idx)} | "
          f"Val: {len(val_idx)} | Test: {len(test_idx)}")

    # ── 4. Create subset datasets with appropriate transforms ──
    train_dataset = _TransformSubset(full_dataset, train_idx, get_train_transforms())
    val_dataset = _TransformSubset(full_dataset, val_idx, get_eval_transforms())
    test_dataset = _TransformSubset(full_dataset, test_idx, get_eval_transforms())

    # ── 5. Build DataLoaders ──
    loaders = {
        "train": DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=False,
        ),
        "val": DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        ),
    }
    return loaders


# ──────────────────────────────────────────────────────────────────────────────
# Helper: Subset with independent transforms
# ──────────────────────────────────────────────────────────────────────────────

class _TransformSubset(Dataset):
    """
    Wraps a Subset of MaskDataset but applies its own transform.

    This is necessary because train and val/test subsets need different
    augmentation pipelines, but they share the same underlying dataset.
    """

    def __init__(self, dataset: MaskDataset, indices: List[int],
                 transform: transforms.Compose):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        img_path, label = self.dataset.samples[real_idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
