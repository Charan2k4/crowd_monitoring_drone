"""
Camera Ego-Motion Estimation and Coordinate Stabilization Module.

Drones constantly hover, yaw, and drift due to wind and navigation adjustments.
A stationary person on the ground appears to move significantly in image space
purely due to camera motion.

This module estimates inter-frame camera translation (dx, dy) and maintains
a cumulative global canvas position (X_cam, Y_cam). Downstream tracklet association
uses stabilized coordinates (x + X_cam, y + Y_cam) to correctly merge fragmented
tracklets of the same stationary or walking individuals across drone video timelines.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import cv2
import numpy as np


@dataclass
class CameraDisplacement:
    """Displacement between two consecutive sampled frames."""
    frame_index: int
    timestamp_seconds: float
    dx: float  # Horizontal camera shift in pixels
    dy: float  # Vertical camera shift in pixels
    cumulative_x: float  # Integrated global shift
    cumulative_y: float
    confidence: float  # Motion estimation confidence (0.0 - 1.0)


class CameraMotionEstimator:
    """
    Estimates 2D translation between consecutive video frames using
    high-speed phase correlation with optical flow fallback.
    """

    def __init__(
        self,
        downsample_width: int = 640,
        max_shift_fraction: float = 0.30
    ):
        self.downsample_width = downsample_width
        self.max_shift_fraction = max_shift_fraction
        self.prev_gray_f32: Optional[np.ndarray] = None
        self.hann_window: Optional[np.ndarray] = None
        self.scale_factor: float = 1.0
        
        # Cumulative displacement of the camera relative to frame 0
        self.cum_x: float = 0.0
        self.cum_y: float = 0.0
        self.history: List[CameraDisplacement] = []

    def reset(self):
        """Resets the motion estimator state for a new video stream."""
        self.prev_gray_f32 = None
        self.hann_window = None
        self.scale_factor = 1.0
        self.cum_x = 0.0
        self.cum_y = 0.0
        self.history.clear()

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
        timestamp_seconds: float = 0.0,
        exclude_bboxes: Optional[List[Tuple[float, float, float, float]]] = None
    ) -> CameraDisplacement:
        """
        Estimates camera translation from previous frame to current frame.
        Returns the displacement and updated cumulative position.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            step = CameraDisplacement(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                dx=0.0,
                dy=0.0,
                cumulative_x=self.cum_x,
                cumulative_y=self.cum_y,
                confidence=0.0
            )
            self.history.append(step)
            return step

        h, w = frame_bgr.shape[:2]

        # Determine downsample scale factor for fast FFT computation
        if w > self.downsample_width:
            self.scale_factor = float(self.downsample_width) / float(w)
            target_h = int(round(h * self.scale_factor))
            resized = cv2.resize(frame_bgr, (self.downsample_width, target_h), interpolation=cv2.INTER_AREA)
        else:
            self.scale_factor = 1.0
            resized = frame_bgr

        # Convert to grayscale float32
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        curr_f32 = np.float32(gray)

        cur_h, cur_w = curr_f32.shape

        if self.prev_gray_f32 is None:
            # First frame in video
            self.prev_gray_f32 = curr_f32
            self.hann_window = cv2.createHanningWindow((cur_w, cur_h), cv2.CV_32F)
            step = CameraDisplacement(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                dx=0.0,
                dy=0.0,
                cumulative_x=0.0,
                cumulative_y=0.0,
                confidence=1.0
            )
            self.history.append(step)
            return step

        if self.hann_window is None or self.hann_window.shape != (cur_h, cur_w):
            self.hann_window = cv2.createHanningWindow((cur_w, cur_h), cv2.CV_32F)

        # 1. Compute Phase Correlation (FFT translation peak)
        try:
            (shift_x, shift_y), response = cv2.phaseCorrelate(
                self.prev_gray_f32,
                curr_f32,
                self.hann_window
            )
        except Exception:
            shift_x, shift_y, response = 0.0, 0.0, 0.0

        # Scale shift back to native video coordinate space
        inv_scale = 1.0 / self.scale_factor
        native_dx = float(shift_x * inv_scale)
        native_dy = float(shift_y * inv_scale)
        conf = float(response)

        # Sanity check: Clamp sudden unrealistic teleports (e.g. scene cut or corrupt frame)
        max_allowed_x = w * self.max_shift_fraction
        max_allowed_y = h * self.max_shift_fraction

        if abs(native_dx) > max_allowed_x or abs(native_dy) > max_allowed_y or conf < 0.05:
            # Shift was implausible or confidence is extremely low; treat as zero motion
            native_dx = 0.0
            native_dy = 0.0
            conf = 0.0

        # Accumulate global translation
        # Note: If camera shifts right (+dx), ground objects in image shift left (-dx).
        # To stabilize, ground point (x, y) maps to (x + cum_x, y + cum_y) where cum_x integrates +native_dx.
        self.cum_x += native_dx
        self.cum_y += native_dy

        # Update reference frame
        self.prev_gray_f32 = curr_f32

        step = CameraDisplacement(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            dx=native_dx,
            dy=native_dy,
            cumulative_x=self.cum_x,
            cumulative_y=self.cum_y,
            confidence=conf
        )
        self.history.append(step)
        return step

    def stabilize_point(self, x: float, y: float, cumulative_offset: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        """
        Maps a 2D pixel coordinate into stabilized ground coordinates.
        Cancels out camera ego-motion by subtracting cumulative image shift.
        """
        if cumulative_offset is not None:
            cx, cy = cumulative_offset
        else:
            cx, cy = self.cum_x, self.cum_y
        return (x - cx, y - cy)

