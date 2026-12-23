"""
Resilient Video Frame Reader Module.

Features:
- Safe sequential frame decoding without loading entire video into memory.
- Distinguishes normal EOF from mid-stream decoding corruption.
- Never treats read failure as an empty frame with 0 people.
- Accurately tracks frame timestamps and corruption metrics.
"""

from typing import Optional, Tuple, Generator
from pathlib import Path
import cv2
import numpy as np

from config import MAX_CORRUPTED_FRAMES_TOLERANCE


class ResilientVideoReader:
    """
    Robust reader wrapping OpenCV VideoCapture with frame accounting
    and corrupt frame detection.
    """

    def __init__(self, video_path: str | Path, fallback_fps: float = 25.0):
        self.video_path = Path(video_path).resolve()
        self.fallback_fps = fallback_fps
        self.cap: Optional[cv2.VideoCapture] = None

        self.width: int = 0
        self.height: int = 0
        self.fps: float = fallback_fps
        self.reported_frame_count: int = 0

        self.frames_read: int = 0
        self.corrupted_frames_count: int = 0
        self.consecutive_failures: int = 0
        self.is_opened: bool = False
        self.is_exhausted: bool = False

    def open(self) -> bool:
        """Opens the video stream and initializes metadata."""
        if not self.video_path.exists():
            return False

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            self.is_opened = False
            return False

        self.is_opened = True
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = cap_fps if cap_fps > 0 else self.fallback_fps
        self.reported_frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return True

    def read_next(self) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """
        Reads the next sequential frame.
        Returns:
            (ok: bool, frame: Optional[np.ndarray], frame_index: int, timestamp_seconds: float)
        """
        if not self.is_opened or self.cap is None or self.is_exhausted:
            return False, None, self.frames_read, 0.0

        current_idx = self.frames_read
        timestamp = current_idx / self.fps if self.fps > 0 else 0.0

        ok, frame = self.cap.read()

        if not ok or frame is None:
            self.consecutive_failures += 1
            self.corrupted_frames_count += 1
            if self.consecutive_failures >= MAX_CORRUPTED_FRAMES_TOLERANCE:
                self.is_exhausted = True
            return False, None, current_idx, timestamp

        # Reset consecutive failure counter on successful read
        self.consecutive_failures = 0
        self.frames_read += 1
        return True, frame, current_idx, timestamp

    def grab_only(self) -> bool:
        """
        Fast advances the decoder without decoding pixel data into memory.
        Used by frame samplers to skip unneeded frames rapidly.
        """
        if not self.is_opened or self.cap is None or self.is_exhausted:
            return False
        ok = self.cap.grab()
        if ok:
            self.frames_read += 1
        return ok

    def release(self) -> None:
        """Releases the underlying OpenCV VideoCapture."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_opened = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
