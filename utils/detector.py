# ==============================================================================
# utils/detector.py — YOLOv8 Face Detection Wrapper
# ==============================================================================
# Provides a clean interface for face detection using YOLOv8.
# Handles model loading, inference, confidence thresholding, and NMS.
#
# The detector returns a list of face bounding boxes with confidence scores,
# ready for downstream mask classification.
# ==============================================================================

import os
from typing import List, Tuple, Optional

import numpy as np
import cv2
from ultralytics import YOLO

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# Type alias for a single detection: (x1, y1, x2, y2, confidence)
Detection = Tuple[int, int, int, int, float]


class FaceDetector:
    """
    YOLOv8-based face detector.

    Wraps the Ultralytics YOLO model and provides a simple `detect(frame)`
    interface that returns face bounding boxes with confidence scores.

    Usage:
        detector = FaceDetector()
        faces = detector.detect(frame)
        for (x1, y1, x2, y2, conf) in faces:
            face_crop = frame[y1:y2, x1:x2]
    """

    def __init__(
        self,
        model_path: str = None,
        conf_threshold: float = None,
        iou_threshold: float = None,
        img_size: int = None,
        device: str = None,
    ):
        """
        Initialize the face detector.

        Args:
            model_path:     Path to YOLOv8 model weights (.pt file).
                            Falls back to 'yolov8n.pt' if the face-specific
                            model is not found.
            conf_threshold: Minimum confidence for a detection to be accepted.
            iou_threshold:  IoU threshold for Non-Maximum Suppression.
            img_size:       Input image size for the YOLO model.
            device:         Device string ('cuda', 'cpu', or None for auto).
        """
        self.conf_threshold = conf_threshold or config.FACE_CONF_THRESHOLD
        self.iou_threshold = iou_threshold or config.FACE_IOU_THRESHOLD
        self.img_size = img_size or config.FACE_IMG_SIZE
        self.device = device or str(config.DEVICE)

        # ── Load the YOLO model ──
        model_path = model_path or config.FACE_DETECTOR_MODEL
        if os.path.exists(model_path):
            print(f"[DETECTOR] Loading face model: {model_path}")
            self.model = YOLO(model_path)
        else:
            # Fallback: use the general-purpose YOLOv8n model.
            # It detects 'person' (class 0) — we'll use it as a rough proxy.
            fallback = "yolov8n.pt"
            print(f"[DETECTOR] Face model not found at {model_path}.")
            print(f"[DETECTOR] Falling back to general model: {fallback}")
            self.model = YOLO(fallback)
            self._using_fallback = True

        # Track whether we're using a face-specific model or the fallback
        self._using_fallback = not os.path.exists(model_path)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect faces in a single BGR frame.

        Args:
            frame: Input image in BGR format (as returned by OpenCV).

        Returns:
            List of detections, each as (x1, y1, x2, y2, confidence).
            Coordinates are in pixel space, clipped to frame boundaries.
            Returns an empty list if no faces are found.
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]

        # Run YOLOv8 inference (verbose=False suppresses per-frame logging)
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []

        # Parse results — results is a list; we always pass a single frame
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # When using fallback (general YOLO), only keep 'person' class (0)
                    if self._using_fallback:
                        cls_id = int(box.cls[0])
                        if cls_id != 0:  # 0 = 'person' in COCO
                            continue

                    # Extract bounding box coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])

                    # Clip coordinates to frame boundaries
                    x1 = max(0, int(x1))
                    y1 = max(0, int(y1))
                    x2 = min(w, int(x2))
                    y2 = min(h, int(y2))

                    # Skip degenerate boxes (zero width/height)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    detections.append((x1, y1, x2, y2, conf))

        return detections

    def crop_faces(
        self, frame: np.ndarray, detections: List[Detection],
        padding: float = 0.1
    ) -> List[np.ndarray]:
        """
        Crop detected face regions from the frame with optional padding.

        Args:
            frame:      Input BGR image.
            detections: List of (x1, y1, x2, y2, conf) tuples.
            padding:    Fractional padding to add around each face (0.1 = 10%).

        Returns:
            List of cropped face images (BGR numpy arrays).
        """
        h, w = frame.shape[:2]
        crops = []

        for (x1, y1, x2, y2, _) in detections:
            # Compute padding in pixels
            bw, bh = x2 - x1, y2 - y1
            pad_x = int(bw * padding)
            pad_y = int(bh * padding)

            # Apply padding, clipped to frame
            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(w, x2 + pad_x)
            py2 = min(h, y2 + pad_y)

            crop = frame[py1:py2, px1:px2]
            if crop.size > 0:
                crops.append(crop)

        return crops
