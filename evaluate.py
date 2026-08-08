# ==============================================================================
# evaluate.py — Model Evaluation & Metrics Reporting
# ==============================================================================
# Tests the trained mask classifier on a held-out test set and reports:
#   - Per-class Precision, Recall, F1-score
#   - Overall Accuracy
#   - Confusion Matrix (printed and optionally saved as an image)
#
# Usage:
#   python evaluate.py --data-dir data --model-path models/mask_classifier.pth
#   python evaluate.py --save-errors   # saves misclassified images to output/
# ==============================================================================

import os
import sys
import argparse
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

import config
from utils.data_loader import get_data_loaders
from utils.classifier import MaskClassifier


def evaluate_classifier(args: argparse.Namespace) -> None:
    """
    Evaluate the mask classifier on the test set.

    Steps:
      1. Load the test DataLoader (same split as training)
      2. Run inference on every test sample
      3. Compute and display metrics
      4. Optionally save misclassified images for error analysis
    """
    print("=" * 60)
    print("  MASK CLASSIFIER EVALUATION")
    print("=" * 60)

    device = config.DEVICE
    print(f"[EVAL] Device: {device}")

    # ── 1. Load test data ──
    print(f"[EVAL] Loading dataset from: {args.data_dir}")
    loaders = get_data_loaders(data_dir=args.data_dir)
    test_loader = loaders["test"]
    print(f"[EVAL] Test samples: {len(test_loader.dataset)}")

    # ── 2. Load trained model ──
    model_path = args.model_path or config.MASK_CLASSIFIER_MODEL
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("[ERROR] Train the model first with: python train.py")
        sys.exit(1)

    classifier = MaskClassifier(model_path=model_path, device=device)
    model = classifier.model
    model.eval()

    # ── 3. Run inference on test set ──
    all_preds: List[int] = []
    all_labels: List[int] = []

    print("[EVAL] Running inference on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── 4. Compute metrics ──
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="weighted")
    recall = recall_score(all_labels, all_preds, average="weighted")
    f1 = f1_score(all_labels, all_preds, average="weighted")

    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n  Overall Accuracy:  {accuracy:.4f}  ({accuracy:.2%})")
    print(f"  Weighted Precision: {precision:.4f}")
    print(f"  Weighted Recall:    {recall:.4f}")
    print(f"  Weighted F1-Score:  {f1:.4f}")

    # ── 5. Detailed classification report ──
    print("\n" + "-" * 60)
    print("  PER-CLASS METRICS")
    print("-" * 60)
    report = classification_report(
        all_labels, all_preds,
        target_names=config.CLASS_NAMES,
        digits=4,
    )
    print(report)

    # ── 6. Confusion matrix ──
    cm = confusion_matrix(all_labels, all_preds)
    print("-" * 60)
    print("  CONFUSION MATRIX")
    print("-" * 60)
    print(f"  {'':>12} {'Pred Mask':>12} {'Pred No Mask':>14}")
    print(f"  {'True Mask':>12} {cm[0][0]:>12} {cm[0][1]:>14}")
    print(f"  {'True No Mask':>12} {cm[1][0]:>12} {cm[1][1]:>14}")
    print()

    # ── 7. Save confusion matrix plot ──
    _save_confusion_matrix(cm, config.CLASS_NAMES, args.output_dir)

    # ── 8. Save misclassified examples (optional) ──
    if args.save_errors:
        _save_misclassified(
            test_loader.dataset, all_preds, all_labels, args.output_dir
        )


def _save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_dir: str,
) -> None:
    """
    Save a confusion matrix as a styled heatmap image.

    Args:
        cm:          Confusion matrix (numpy array).
        class_names: List of class names for axis labels.
        output_dir:  Directory to save the plot.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix",
    )

    # Annotate cells with counts
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[EVAL] Confusion matrix saved to: {save_path}")


def _save_misclassified(
    dataset,
    predictions: np.ndarray,
    labels: np.ndarray,
    output_dir: str,
    max_save: int = 50,
) -> None:
    """
    Save misclassified test images for error analysis.

    Args:
        dataset:     Test dataset (with .dataset.samples accessible).
        predictions: Predicted label indices.
        labels:      Ground truth label indices.
        output_dir:  Directory to save error images.
        max_save:    Maximum number of misclassified images to save.
    """
    errors_dir = os.path.join(output_dir, "misclassified")
    os.makedirs(errors_dir, exist_ok=True)

    misclassified_indices = np.where(predictions != labels)[0]
    num_errors = len(misclassified_indices)
    print(f"[EVAL] Misclassified samples: {num_errors} / {len(labels)}")

    if num_errors == 0:
        print("[EVAL] No misclassified samples — perfect accuracy!")
        return

    # Save up to max_save misclassified images
    import shutil
    saved = 0
    for idx in misclassified_indices[:max_save]:
        # Access the underlying image path from the _TransformSubset
        try:
            real_idx = dataset.indices[idx]
            img_path, true_label = dataset.dataset.samples[real_idx]
        except (AttributeError, IndexError):
            continue

        pred_label = int(predictions[idx])
        true_name = config.CLASS_NAMES[true_label]
        pred_name = config.CLASS_NAMES[pred_label]

        dest_name = f"true_{true_name}_pred_{pred_name}_{os.path.basename(img_path)}"
        dest_path = os.path.join(errors_dir, dest_name)
        shutil.copy2(img_path, dest_path)
        saved += 1

    print(f"[EVAL] Saved {saved} misclassified images to: {errors_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate the mask classifier on a test set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=str, default=config.DATA_DIR,
        help="Path to the dataset directory.",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to trained classifier weights (.pth).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=config.OUTPUT_DIR,
        help="Directory to save evaluation outputs (confusion matrix, errors).",
    )
    parser.add_argument(
        "--save-errors", action="store_true",
        help="Save misclassified test images for error analysis.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_classifier(args)
