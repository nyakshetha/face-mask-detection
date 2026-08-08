# ==============================================================================
# utils/visualizer.py — Drawing & Annotation Utilities
# ==============================================================================
# Provides functions for drawing bounding boxes, labels, confidence scores,
# and FPS counters on OpenCV frames. All drawing is done in-place on the frame.
# ==============================================================================

from typing import Tuple

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Color Constants (BGR format for OpenCV)
# ──────────────────────────────────────────────────────────────────────────────
COLOR_MASK = (0, 200, 0)          # Green — face with mask
COLOR_NO_MASK = (0, 0, 220)      # Red — face without mask
COLOR_UNKNOWN = (200, 200, 0)    # Cyan — low-confidence or unknown
COLOR_FPS = (255, 255, 255)      # White — FPS counter text
COLOR_BG = (0, 0, 0)             # Black — label background

# Font settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2
BOX_THICKNESS = 2


def get_color_for_label(label: str) -> Tuple[int, int, int]:
    """
    Return a BGR color based on the classification label.

    Args:
        label: "Mask", "No Mask", or any other string.

    Returns:
        BGR color tuple.
    """
    if label == "Mask":
        return COLOR_MASK
    elif label == "No Mask":
        return COLOR_NO_MASK
    else:
        return COLOR_UNKNOWN


def draw_detection(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    color: Tuple[int, int, int] = None,
) -> None:
    """
    Draw a single detection on the frame: bounding box + label + confidence.

    Args:
        frame:      BGR image (modified in-place).
        bbox:       (x1, y1, x2, y2) bounding box coordinates.
        label:      Classification label ("Mask" or "No Mask").
        confidence: Classification confidence (0.0 – 1.0).
        color:      Override color (BGR). If None, auto-selected from label.
    """
    x1, y1, x2, y2 = bbox
    color = color or get_color_for_label(label)

    # ── Draw bounding box ──
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

    # ── Prepare label text ──
    text = f"{label}: {confidence:.0%}"
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)

    # Position the label above the bounding box (or below if too close to top)
    label_y = y1 - 10 if y1 - 10 > text_h else y1 + text_h + 10

    # Draw filled background rectangle for readability
    bg_x1 = x1
    bg_y1 = label_y - text_h - 4
    bg_x2 = x1 + text_w + 8
    bg_y2 = label_y + 4
    cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)

    # Draw text on the background
    cv2.putText(
        frame, text, (x1 + 4, label_y),
        FONT, FONT_SCALE, COLOR_BG, FONT_THICKNESS, cv2.LINE_AA
    )


def draw_all_detections(
    frame: np.ndarray,
    detections: list,
    classifications: list,
) -> None:
    """
    Draw all detections and their classifications on a frame.

    Args:
        frame:            BGR image (modified in-place).
        detections:       List of (x1, y1, x2, y2, det_conf) tuples from FaceDetector.
        classifications:  List of (label, cls_conf) tuples from MaskClassifier.
                          Must be same length as detections.
    """
    for i, (x1, y1, x2, y2, _det_conf) in enumerate(detections):
        if i < len(classifications):
            label, cls_conf = classifications[i]
        else:
            label, cls_conf = "Unknown", 0.0

        draw_detection(frame, (x1, y1, x2, y2), label, cls_conf)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """
    Draw an FPS counter in the top-left corner of the frame.

    Args:
        frame: BGR image (modified in-place).
        fps:   Current frames per second value.
    """
    text = f"FPS: {fps:.1f}"
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, 0.7, 2)

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (text_w + 20, text_h + 20), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # White text
    cv2.putText(frame, text, (14, text_h + 14), FONT, 0.7, COLOR_FPS, 2, cv2.LINE_AA)


def draw_status(frame: np.ndarray, message: str) -> None:
    """
    Draw a status message at the bottom of the frame (e.g. 'No faces detected').

    Args:
        frame:   BGR image (modified in-place).
        message: Status text to display.
    """
    h, w = frame.shape[:2]
    (text_w, text_h), _ = cv2.getTextSize(message, FONT, 0.6, 1)

    # Centered at bottom
    x = (w - text_w) // 2
    y = h - 20

    cv2.putText(frame, message, (x, y), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
