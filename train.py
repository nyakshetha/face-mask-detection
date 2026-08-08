# ==============================================================================
# train.py — Training Pipeline for Face Mask Detection System
# ==============================================================================
# Supports two training modes:
#   1. Mask Classifier (MobileNetV2) — fine-tunes on mask/no-mask face crops
#   2. Face Detector (YOLOv8)        — fine-tunes YOLOv8n on a face dataset
#
# Usage:
#   python train.py --mode classifier --data-dir data --epochs 15
#   python train.py --mode detector --data-dir data/face_yolo --epochs 50
# ==============================================================================

import os
import sys
import argparse
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import config
from utils.data_loader import get_data_loaders
from utils.classifier import MaskClassifier


# ──────────────────────────────────────────────────────────────────────────────
# Classifier Training
# ──────────────────────────────────────────────────────────────────────────────

def train_classifier(args: argparse.Namespace) -> None:
    """
    Fine-tune MobileNetV2 on the mask/no-mask dataset.

    Training loop with:
      - Cross-entropy loss
      - Adam optimizer with configurable learning rate
      - Learning rate scheduler (ReduceLROnPlateau)
      - Best-model checkpointing based on validation accuracy
      - Early stopping after 5 epochs without improvement
    """
    print("=" * 60)
    print("  MASK CLASSIFIER TRAINING (MobileNetV2)")
    print("=" * 60)

    device = config.DEVICE
    print(f"[TRAIN] Device: {device}")

    # ── 1. Load data ──
    print(f"[TRAIN] Loading dataset from: {args.data_dir}")
    loaders = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=config.NUM_WORKERS,
    )

    # ── 2. Build model (with pre-trained ImageNet backbone) ──
    classifier = MaskClassifier(pretrained=True, device=device)
    model = classifier.model
    model.train()

    # ── 3. Loss function and optimizer ──
    criterion = nn.CrossEntropyLoss()

    # Only optimize parameters that require gradients (unfrozen layers + new head)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)
    print(f"[TRAIN] Trainable parameters: "
          f"{sum(p.numel() for p in trainable_params):,}")

    # Reduce LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=True
    )

    # ── 4. Training loop ──
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 5

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    save_path = args.output or config.MASK_CLASSIFIER_MODEL

    for epoch in range(1, args.epochs + 1):
        # ── Train one epoch ──
        train_loss, train_acc = _run_epoch(
            model, loaders["train"], criterion, optimizer, device, is_train=True
        )

        # ── Validate ──
        val_loss, val_acc = _run_epoch(
            model, loaders["val"], criterion, None, device, is_train=False
        )

        # Step the LR scheduler based on validation loss
        scheduler.step(val_loss)

        # ── Logging ──
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.2%} | "
            f"LR: {current_lr:.1e}"
        )

        # ── Checkpointing: save best model ──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ New best model saved → {save_path} (Val Acc: {val_acc:.2%})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"  ✗ Early stopping after {early_stop_patience} epochs "
                      f"without improvement.")
                break

    print(f"\n[TRAIN] Training complete. Best Val Accuracy: {best_val_acc:.2%}")
    print(f"[TRAIN] Model saved to: {save_path}")


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    is_train: bool,
) -> Tuple[float, float]:
    """
    Run a single training or validation epoch.

    Args:
        model:     The neural network model.
        loader:    DataLoader for train or val split.
        criterion: Loss function (CrossEntropyLoss).
        optimizer: Optimizer (only used if is_train=True).
        device:    Torch device.
        is_train:  If True, backpropagate and update weights.

    Returns:
        (average_loss, accuracy) for the epoch.
    """
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # Use tqdm for a progress bar
    desc = "Training" if is_train else "Validating"
    pbar = tqdm(loader, desc=desc, leave=False)

    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                # Backward pass and weight update
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Track metrics
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            running_acc = correct / total if total > 0 else 0
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{running_acc:.2%}")

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


# ──────────────────────────────────────────────────────────────────────────────
# Face Detector Training (YOLOv8)
# ──────────────────────────────────────────────────────────────────────────────

def train_detector(args: argparse.Namespace) -> None:
    """
    Fine-tune YOLOv8n on a face detection dataset using the Ultralytics API.

    Expects the dataset in YOLO format with a data.yaml config file.
    See README.md for dataset preparation instructions.
    """
    from ultralytics import YOLO

    print("=" * 60)
    print("  FACE DETECTOR TRAINING (YOLOv8)")
    print("=" * 60)

    # Load base model (pre-trained on COCO)
    base_model = args.base_model or "yolov8n.pt"
    print(f"[TRAIN] Base model: {base_model}")

    model = YOLO(base_model)

    # data.yaml should define train/val paths and class names
    data_yaml = os.path.join(args.data_dir, "data.yaml")
    if not os.path.exists(data_yaml):
        print(f"[ERROR] data.yaml not found at: {data_yaml}")
        print("[ERROR] Create a YOLO-format data.yaml with paths to your face dataset.")
        sys.exit(1)

    print(f"[TRAIN] Dataset config: {data_yaml}")
    print(f"[TRAIN] Training for {args.epochs} epochs...")

    # Ultralytics handles the full training loop, logging, and checkpointing
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=config.FACE_IMG_SIZE,
        device=str(config.DEVICE),
        project=config.MODELS_DIR,
        name="yolov8n-face",
        exist_ok=True,
        verbose=True,
    )

    # Copy best weights to the expected path
    best_weights = os.path.join(
        config.MODELS_DIR, "yolov8n-face", "weights", "best.pt"
    )
    if os.path.exists(best_weights):
        import shutil
        dest = args.output or config.FACE_DETECTOR_MODEL
        shutil.copy2(best_weights, dest)
        print(f"[TRAIN] Best detector weights saved to: {dest}")
    else:
        print(f"[TRAIN] WARNING: Could not find best weights at {best_weights}")

    print("[TRAIN] Face detector training complete.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train face mask detection models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode", type=str, default="classifier",
        choices=["classifier", "detector"],
        help="Training mode: 'classifier' (MobileNetV2 mask classifier) "
             "or 'detector' (YOLOv8 face detector).",
    )
    parser.add_argument(
        "--data-dir", type=str, default=config.DATA_DIR,
        help="Path to the dataset directory.",
    )
    parser.add_argument(
        "--epochs", type=int, default=config.TRAIN_EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=config.TRAIN_BATCH_SIZE,
        help="Training batch size.",
    )
    parser.add_argument(
        "--lr", type=float, default=config.TRAIN_LR,
        help="Learning rate (classifier mode only).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save the trained model. Defaults to config paths.",
    )
    parser.add_argument(
        "--base-model", type=str, default=None,
        help="Base YOLO model for detector training (e.g., 'yolov8n.pt').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    start_time = time.time()

    if args.mode == "classifier":
        train_classifier(args)
    elif args.mode == "detector":
        train_detector(args)
    else:
        print(f"[ERROR] Unknown mode: {args.mode}")
        sys.exit(1)

    elapsed = time.time() - start_time
    print(f"\n[DONE] Total training time: {elapsed / 60:.1f} minutes")
