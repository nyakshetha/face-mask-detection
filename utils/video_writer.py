# ==============================================================================
# utils/video_writer.py — Video & Image Saving Utilities
# ==============================================================================
# Provides a VideoSaver class for recording annotated webcam output to MP4,
# and a helper for saving individual annotated frames as images.
# ==============================================================================

import os
from typing import Optional

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class VideoSaver:
    """
    Records annotated frames to a video file using OpenCV's VideoWriter.

    Usage:
        saver = VideoSaver("output/result.mp4", fps=20.0)
        while capturing:
            saver.write(frame)
        saver.release()
    """

    def __init__(
        self,
        output_path: str = None,
        fps: float = None,
        codec: str = None,
        frame_size: tuple = None,
    ):
        """
        Initialize the video writer.

        Args:
            output_path: Path for the output video file.
            fps:         Frames per second for the output video.
            codec:       FourCC codec string (e.g., 'mp4v', 'XVID').
            frame_size:  (width, height) tuple. If None, auto-detected from first frame.
        """
        self.output_path = output_path or config.OUTPUT_VIDEO_PATH
        self.fps = fps or config.OUTPUT_VIDEO_FPS
        self.codec = codec or config.OUTPUT_VIDEO_CODEC
        self.frame_size = frame_size
        self.writer: Optional[cv2.VideoWriter] = None
        self._frame_count = 0

        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

    def write(self, frame: np.ndarray) -> None:
        """
        Write a single frame to the video file.

        The VideoWriter is lazily initialized on the first frame to
        auto-detect the frame size if not provided.

        Args:
            frame: BGR image (numpy array).
        """
        if frame is None or frame.size == 0:
            return

        # Lazy initialization — detect frame size from first frame
        if self.writer is None:
            h, w = frame.shape[:2]
            self.frame_size = self.frame_size or (w, h)
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(
                self.output_path, fourcc, self.fps, self.frame_size
            )
            if not self.writer.isOpened():
                print(f"[VIDEO] ERROR: Could not open video writer: {self.output_path}")
                return
            print(f"[VIDEO] Recording to: {self.output_path} "
                  f"({self.frame_size[0]}x{self.frame_size[1]} @ {self.fps} FPS)")

        # Resize frame if it doesn't match the expected size
        if (frame.shape[1], frame.shape[0]) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)
        self._frame_count += 1

    def release(self) -> None:
        """Release the VideoWriter and finalize the output file."""
        if self.writer is not None:
            self.writer.release()
            print(f"[VIDEO] Saved {self._frame_count} frames to: {self.output_path}")
            self.writer = None

    def __del__(self):
        """Ensure the writer is released on garbage collection."""
        self.release()


def save_frame(frame: np.ndarray, path: str) -> bool:
    """
    Save a single annotated frame as an image file.

    Args:
        frame: BGR image (numpy array).
        path:  Output file path (e.g., 'output/frame_001.jpg').

    Returns:
        True if the frame was saved successfully.
    """
    if frame is None or frame.size == 0:
        return False

    os.makedirs(os.path.dirname(path), exist_ok=True)
    success = cv2.imwrite(path, frame)
    if success:
        print(f"[FRAME] Saved: {path}")
    else:
        print(f"[FRAME] ERROR: Failed to save: {path}")
    return success
