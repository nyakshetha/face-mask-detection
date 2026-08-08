# ==============================================================================
# utils/classifier.py — MobileNetV2 Mask Classifier
# ==============================================================================
# Provides a MobileNetV2-based binary classifier for mask / no-mask detection.
# Includes model construction, single-image inference, and training helpers.
#
# The classifier takes a cropped face image (BGR numpy array or PIL Image)
# and returns ("Mask" or "No Mask", confidence_score).
# ==============================================================================

import os
from typing import Tuple, Optional

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class MaskClassifier:
    """
    MobileNetV2-based face mask classifier.

    Architecture:
      - Base: MobileNetV2 pre-trained on ImageNet
      - Head: Replaced final classifier → Linear(1280, 2) for binary classification
      - Output: softmax probabilities over [Mask, No Mask]

    Usage (inference):
        classifier = MaskClassifier()
        label, confidence = classifier.classify(face_crop_bgr)

    Usage (training):
        classifier = MaskClassifier(pretrained=True)
        model = classifier.model  # access the nn.Module directly
    """

    def __init__(
        self,
        model_path: str = None,
        device: torch.device = None,
        pretrained: bool = False,
    ):
        """
        Initialize the mask classifier.

        Args:
            model_path:  Path to saved weights (.pth). If None and not pretrained,
                         loads from config.MASK_CLASSIFIER_MODEL.
            device:      Torch device (default: auto-detect from config).
            pretrained:  If True, build a fresh model with ImageNet weights
                         (for training). If False, load saved weights.
        """
        self.device = device or config.DEVICE
        self.class_names = config.CLASS_NAMES  # ["Mask", "No Mask"]

        # Build the model architecture
        self.model = self._build_model()

        if pretrained:
            # Fresh model with ImageNet backbone — ready for fine-tuning
            print("[CLASSIFIER] Built MobileNetV2 with ImageNet weights (for training)")
        else:
            # Load trained weights for inference
            model_path = model_path or config.MASK_CLASSIFIER_MODEL
            if os.path.exists(model_path):
                print(f"[CLASSIFIER] Loading weights: {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            else:
                print(f"[CLASSIFIER] WARNING: Weights not found at {model_path}")
                print("[CLASSIFIER] Using un-trained model — predictions will be random.")

        self.model.to(self.device)
        self.model.eval()

        # Preprocessing pipeline for inference (must match training transforms)
        self._preprocess = transforms.Compose([
            transforms.Resize((config.CLASSIFIER_IMG_SIZE, config.CLASSIFIER_IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ])

    @staticmethod
    def _build_model() -> nn.Module:
        """
        Build MobileNetV2 architecture with a custom 2-class classifier head.

        The final classification layer of MobileNetV2 (originally 1000-class)
        is replaced with a 2-class layer for Mask / No Mask classification.
        """
        # Load MobileNetV2 with pre-trained ImageNet weights
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        # Freeze early layers — only fine-tune the classifier head and last few blocks
        # This speeds up training and prevents overfitting on small datasets
        for param in model.features[:14].parameters():
            param.requires_grad = False

        # Replace classifier head: 1280 features → 2 classes
        num_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(num_features, 2),
        )

        return model

    def classify(self, face_image: np.ndarray) -> Tuple[str, float]:
        """
        Classify a single face crop as Mask or No Mask.

        Args:
            face_image: Face crop in BGR format (numpy array from OpenCV).

        Returns:
            Tuple of (class_name, confidence).
            Example: ("Mask", 0.95) or ("No Mask", 0.87)
        """
        # Convert BGR (OpenCV) → RGB (PIL)
        rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # Preprocess and add batch dimension
        input_tensor = self._preprocess(pil_image).unsqueeze(0).to(self.device)

        # Run inference (no gradient computation needed)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, dim=1)

        class_name = self.class_names[predicted_idx.item()]
        conf_value = confidence.item()

        return class_name, conf_value

    def classify_batch(self, face_images: list) -> list:
        """
        Classify a batch of face crops for better GPU utilization.

        Args:
            face_images: List of face crops in BGR format (numpy arrays).

        Returns:
            List of (class_name, confidence) tuples.
        """
        if not face_images:
            return []

        # Preprocess all images into a single batch tensor
        tensors = []
        for face in face_images:
            rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            tensors.append(self._preprocess(pil))

        batch = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            outputs = self.model(batch)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, dim=1)

        results = []
        for i in range(len(face_images)):
            class_name = self.class_names[preds[i].item()]
            conf = confs[i].item()
            results.append((class_name, conf))

        return results
