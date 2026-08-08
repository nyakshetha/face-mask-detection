# ==============================================================================
# main.py — Real-Time Face Mask Detection (Webcam Inference)
# ==============================================================================
# Captures live video from the webcam, detects faces with YOLOv8, classifies
# each face as "Mask" or "No Mask" using MobileNetV2, and displays annotated
# output with bounding boxes, labels, confidence scores, and an FPS counter.
#
# Usage:
#   python main.py                          # Basic webcam inference
#   python main.py --save-video             # Also record to output/output.mp4
#   python main.py --camera 1              # Use a different camera index
#   python main.py --face-conf 0.4         # Lower face detection threshold
#   python main.py --test-mode             # Process 10 frames and exit (testing)
#
# Controls:
#   Q / ESC  → Quit
#   S        → Save current frame as image
# ==============================================================================

import os
import sys
import argparse
import time

import cv2
import numpy as np

import config
from utils.detector import FaceDetector
from utils.classifier import MaskClassifier
from utils.visualizer import draw_all_detections, draw_fps, draw_status
from utils.video_writer import VideoSaver, save_frame


def run_inference(args: argparse.Namespace) -> None:
    """
    Main inference loop: webcam → face detection → mask classification → display.

    Handles camera initialization, per-frame processing, annotation rendering,
    and graceful shutdown on user input or errors.
    """
    print("=" * 60)
    print("  FACE MASK DETECTION — REAL-TIME INFERENCE")
    print("=" * 60)

    # ── 1. Initialize the face detector ──
    print("[INIT] Loading face detector...")
    try:
        detector = FaceDetector(
            model_path=args.face_model,
            conf_threshold=args.face_conf,
        )
    except Exception as e:
        print(f"[ERROR] Failed to load face detector: {e}")
        sys.exit(1)

    # ── 2. Initialize the mask classifier ──
    print("[INIT] Loading mask classifier...")
    try:
        classifier = MaskClassifier(model_path=args.mask_model)
    except Exception as e:
        print(f"[ERROR] Failed to load mask classifier: {e}")
        sys.exit(1)

    # ── 3. Open webcam ──
    camera_index = args.camera
    print(f"[INIT] Opening camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_index}.")
        print("[ERROR] Check that your webcam is connected and not in use.")
        sys.exit(1)

    # Set desired frame dimensions
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INIT] Camera resolution: {actual_w}x{actual_h}")

    # ── 4. Initialize video saver (optional) ──
    video_saver = None
    if args.save_video:
        video_saver = VideoSaver(
            output_path=args.video_output,
            fps=config.OUTPUT_VIDEO_FPS,
        )
        print(f"[INIT] Recording enabled → {args.video_output}")

    # ── 5. Main inference loop ──
    print("\n[RUN] Starting real-time inference...")
    print("[RUN] Press 'Q' or ESC to quit. Press 'S' to save a frame.\n")

    frame_count = 0
    fps = 0.0
    prev_time = time.time()
    fps_update_interval = 0.5  # Update FPS display every 0.5 seconds
    fps_frame_counter = 0
    fps_timer = time.time()
    saved_frame_count = 0

    try:
        while True:
            # ── Read frame ──
            ret, frame = cap.read()
            if not ret or frame is None:
                # Handle frame drops gracefully
                print("[WARN] Frame drop — could not read from camera.")
                continue

            frame_count += 1

            # ── Face detection ──
            detections = detector.detect(frame)

            # ── Mask classification ──
            if detections:
                # Crop all detected faces
                face_crops = detector.crop_faces(frame, detections, padding=0.1)

                # Batch classification for better performance
                if face_crops:
                    classifications = classifier.classify_batch(face_crops)
                else:
                    classifications = []

                # Filter out low-confidence classifications
                filtered_classifications = []
                for label, conf in classifications:
                    if conf >= config.MASK_CONF_THRESHOLD:
                        filtered_classifications.append((label, conf))
                    else:
                        filtered_classifications.append(("Uncertain", conf))
                classifications = filtered_classifications

                # Draw detections and classifications on the frame
                draw_all_detections(frame, detections, classifications)
            else:
                # No faces detected — show status message
                draw_status(frame, "No faces detected")

            # ── FPS calculation (smoothed) ──
            fps_frame_counter += 1
            elapsed = time.time() - fps_timer
            if elapsed >= fps_update_interval:
                fps = fps_frame_counter / elapsed
                fps_frame_counter = 0
                fps_timer = time.time()

            draw_fps(frame, fps)

            # ── Save frame to video (if recording) ──
            if video_saver:
                video_saver.write(frame)

            # ── Display the annotated frame ──
            cv2.imshow("Face Mask Detection", frame)

            # ── Handle keyboard input ──
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q") or key == 27:  # Q or ESC
                print("\n[EXIT] User requested quit.")
                break

            if key == ord("s") or key == ord("S"):
                # Save current frame
                saved_frame_count += 1
                frame_path = os.path.join(
                    config.OUTPUT_DIR,
                    f"frame_{saved_frame_count:04d}.jpg"
                )
                save_frame(frame, frame_path)

            # ── Test mode: process limited frames ──
            if args.test_mode and frame_count >= 10:
                print(f"[TEST] Processed {frame_count} frames — exiting test mode.")
                break

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted by user (Ctrl+C).")

    finally:
        # ── Cleanup ──
        cap.release()
        if video_saver:
            video_saver.release()
        cv2.destroyAllWindows()
        print(f"[DONE] Processed {frame_count} total frames.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time face mask detection from webcam.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--camera", type=int, default=config.CAMERA_INDEX,
        help="Camera index (0 = default webcam).",
    )
    parser.add_argument(
        "--face-model", type=str, default=None,
        help="Path to YOLOv8 face detection model (.pt).",
    )
    parser.add_argument(
        "--mask-model", type=str, default=None,
        help="Path to mask classifier weights (.pth).",
    )
    parser.add_argument(
        "--face-conf", type=float, default=config.FACE_CONF_THRESHOLD,
        help="Minimum confidence for face detection.",
    )
    parser.add_argument(
        "--save-video", action="store_true",
        help="Record annotated output to a video file.",
    )
    parser.add_argument(
        "--video-output", type=str, default=config.OUTPUT_VIDEO_PATH,
        help="Output video file path (used with --save-video).",
    )
    parser.add_argument(
        "--test-mode", action="store_true",
        help="Process 10 frames and exit (for automated testing).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
