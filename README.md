# Face Mask Detection System

Real-time face mask detection using **YOLOv8** for face detection and **MobileNetV2** for mask/no-mask classification. Processes live webcam feeds at ≥15 FPS with annotated bounding boxes, class labels, and confidence scores.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INFERENCE PIPELINE                        │
│                                                              │
│  Webcam Frame ──► YOLOv8 Face Detector ──► Crop Face ROIs   │
│                                                │             │
│       Annotated Frame ◄── MobileNetV2 Classifier ◄──┘       │
│           │                                                  │
│           ├──► Display (OpenCV Window)                       │
│           └──► Save Video / Frames (optional)               │
└─────────────────────────────────────────────────────────────┘
```

| Component | Model | Purpose |
|-----------|-------|---------|
| Face Detector | YOLOv8n | Locates faces in each frame (bounding boxes) |
| Mask Classifier | MobileNetV2 | Classifies each face as "Mask" or "No Mask" |

---

## Project Structure

```
├── config.py              # Centralized configuration (thresholds, paths, hyperparams)
├── main.py                # Real-time webcam inference
├── train.py               # Model training pipeline
├── evaluate.py            # Model evaluation with metrics
├── requirements.txt       # Pinned Python dependencies
├── README.md              # This file
├── models/                # Trained model weights
│   ├── yolov8n-face.pt    # YOLOv8 face detector weights
│   └── mask_classifier.pth # MobileNetV2 mask classifier weights
├── data/                  # Dataset directory (download here)
│   ├── with_mask/         # Images of faces wearing masks
│   └── without_mask/      # Images of faces without masks
├── utils/
│   ├── __init__.py
│   ├── data_loader.py     # Dataset loading, splitting, augmentation
│   ├── detector.py        # YOLOv8 face detection wrapper
│   ├── classifier.py      # MobileNetV2 mask classifier wrapper
│   ├── visualizer.py      # Bounding box & label drawing utilities
│   └── video_writer.py    # Video/image saving utilities
└── output/                # Saved videos, frames, evaluation outputs
```

---

## Prerequisites

- **Python** 3.8 or higher
- **Webcam** (built-in or USB)
- **GPU** (optional, recommended for training; inference runs fine on CPU)

---

## Installation

### 1. Clone or download this project

```bash
cd Yakshethaa_project
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on PyTorch**: If you have a CUDA-capable GPU, install the CUDA version of PyTorch for faster training:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Dataset Setup

### Mask Classifier Dataset

This project uses the [Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) by Omkar Gurav on Kaggle.

**Download instructions:**

1. Go to: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
2. Click **"Download"** (requires a free Kaggle account)
3. Extract the archive into the `data/` directory:
   ```
   data/
   ├── with_mask/          # ~3,725 face images with masks
   └── without_mask/       # ~3,828 face images without masks
   ```

**Alternative:** Any dataset with `with_mask/` and `without_mask/` subdirectories will work.

**Data split** (handled automatically by `train.py`):
- **80%** Training
- **10%** Validation
- **10%** Test

### Face Detector Model

The face detector uses a YOLOv8 model. Options:

1. **Pre-trained face model** (recommended): Download a YOLOv8 face detection model and place it at `models/yolov8n-face.pt`
2. **Fallback**: If no face-specific model is found, the system automatically falls back to the general YOLOv8n model (detects people instead of faces — less precise but functional)
3. **Train your own**: Use `python train.py --mode detector` with a YOLO-format face dataset

---

## Usage

### 1. Train the Mask Classifier

```bash
# Train with default settings (15 epochs, batch size 32)
python train.py --mode classifier --data-dir data

# Custom training
python train.py --mode classifier --data-dir data --epochs 25 --batch-size 64 --lr 0.0001
```

The best model is automatically saved to `models/mask_classifier.pth`.

### 2. Evaluate the Model

```bash
# Basic evaluation (prints accuracy, precision, recall, F1)
python evaluate.py --data-dir data

# Also save misclassified images for error analysis
python evaluate.py --data-dir data --save-errors
```

**Output:**
- Per-class metrics (Precision, Recall, F1-score)
- Overall accuracy
- Confusion matrix (saved to `output/confusion_matrix.png`)
- Misclassified images (with `--save-errors`)

### 3. Run Real-Time Inference

```bash
# Basic webcam inference
python main.py

# Record annotated output to video
python main.py --save-video

# Use a different camera
python main.py --camera 1

# Lower the face detection threshold (detect more faces)
python main.py --face-conf 0.3

# Quick test (process 10 frames and exit)
python main.py --test-mode
```

**Controls during inference:**
| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |
| `S` | Save current frame to `output/` |

### 4. Train a Face Detector (Optional)

```bash
# Requires a YOLO-format face dataset with data.yaml
python train.py --mode detector --data-dir data/face_yolo --epochs 50
```

---

## Configuration

All tunable parameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FACE_CONF_THRESHOLD` | 0.5 | Minimum confidence for face detection |
| `MASK_CONF_THRESHOLD` | 0.5 | Minimum confidence for mask classification |
| `FRAME_WIDTH` | 640 | Webcam capture width |
| `FRAME_HEIGHT` | 480 | Webcam capture height |
| `TRAIN_EPOCHS` | 15 | Training epochs |
| `TRAIN_BATCH_SIZE` | 32 | Training batch size |
| `TRAIN_LR` | 1e-4 | Learning rate |
| `DEVICE` | Auto | `cuda` if available, else `cpu` |

---

## Model Details

### MobileNetV2 Mask Classifier

- **Architecture**: MobileNetV2 (pre-trained on ImageNet)
- **Modifications**: Final classifier layer replaced with `Linear(1280, 2)`
- **Frozen layers**: First 14 feature blocks (transfer learning)
- **Training**: Cross-entropy loss, Adam optimizer, ReduceLROnPlateau scheduler
- **Input**: 224×224 RGB face crops, normalized to ImageNet statistics
- **Output**: Softmax probabilities over [Mask, No Mask]

### YOLOv8 Face Detector

- **Architecture**: YOLOv8n (nano variant for speed)
- **Inference**: Runs at 640px input size with NMS
- **Fallback**: Uses general YOLOv8n (COCO person class) if face model unavailable

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Cannot open camera` | Check webcam connection; try `--camera 1` |
| `Model not found` | Train first with `python train.py` |
| `No faces detected` | Lower threshold: `--face-conf 0.3` |
| `Low FPS` | Ensure GPU is detected; reduce `FRAME_WIDTH`/`FRAME_HEIGHT` |
| `CUDA out of memory` | Reduce `TRAIN_BATCH_SIZE` in `config.py` |
| `No images found` | Ensure dataset has `with_mask/` and `without_mask/` subdirectories |

---

## License

This project is for educational purposes. The dataset is provided by [Omkar Gurav on Kaggle](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) under its respective license.
