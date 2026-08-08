# ==============================================================================
# config.py — Centralized Configuration for Face Mask Detection System
# ==============================================================================
# All tunable parameters (model paths, thresholds, hyperparameters, device
# settings) live here so that no other module needs hard-coded constants.
# ==============================================================================

import os
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Project Paths
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# ──────────────────────────────────────────────────────────────────────────────
# Model Paths
# ──────────────────────────────────────────────────────────────────────────────
# YOLOv8 face detection model — download or train, then place here.
# If the file does not exist, the detector will fall back to the general
# 'yolov8n.pt' model from Ultralytics hub (auto-downloaded).
FACE_DETECTOR_MODEL = os.path.join(MODELS_DIR, "yolov8n-face.pt")

# MobileNetV2 mask classifier — produced by train.py.
MASK_CLASSIFIER_MODEL = os.path.join(MODELS_DIR, "mask_classifier.pth")

# ──────────────────────────────────────────────────────────────────────────────
# Device Configuration
# ──────────────────────────────────────────────────────────────────────────────
# Auto-select: CUDA → CPU.  Override by setting DEVICE explicitly.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# Face Detection Settings
# ──────────────────────────────────────────────────────────────────────────────
FACE_CONF_THRESHOLD = 0.5      # Minimum confidence to accept a detected face
FACE_IOU_THRESHOLD = 0.45      # IoU threshold for Non-Maximum Suppression
FACE_IMG_SIZE = 640             # Input image size for YOLOv8

# ──────────────────────────────────────────────────────────────────────────────
# Mask Classification Settings
# ──────────────────────────────────────────────────────────────────────────────
MASK_CONF_THRESHOLD = 0.5      # Minimum confidence to display a classification
CLASSIFIER_IMG_SIZE = 224       # Input size expected by MobileNetV2
CLASS_NAMES = ["Mask", "No Mask"]

# ImageNet normalization statistics used by torchvision pre-trained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────────────────────────────────────
# Webcam / Display Settings
# ──────────────────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0               # Default camera (0 = built-in webcam)
FRAME_WIDTH = 640              # Desired capture width (pixels)
FRAME_HEIGHT = 480             # Desired capture height (pixels)

# ──────────────────────────────────────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────────────────────────────────────
TRAIN_EPOCHS = 15              # Number of training epochs for the classifier
TRAIN_BATCH_SIZE = 32          # Batch size for training
TRAIN_LR = 1e-4                # Initial learning rate (Adam)
TRAIN_VAL_SPLIT = 0.1          # Fraction of data used for validation
TRAIN_TEST_SPLIT = 0.1         # Fraction of data used for testing
NUM_WORKERS = 2                # DataLoader worker processes

# ──────────────────────────────────────────────────────────────────────────────
# Output / Recording Settings
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_DIR, "output.mp4")
OUTPUT_VIDEO_FPS = 20.0        # Frame rate for saved video
OUTPUT_VIDEO_CODEC = "mp4v"    # FourCC codec for VideoWriter
