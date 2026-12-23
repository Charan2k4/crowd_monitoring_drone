"""
YOLO11 Person Detection Module.

Features:
- Encapsulates YOLO11 inference restricted strictly to person class (COCO 0).
- Configurable confidence threshold, IOU threshold, and image size.
- GPU acceleration with automatic CPU fallback.
- Explicit VRAM footprint management for 4 GB GPUs (torch.no_grad, cache cleanup).
- Model instance caching so weights are loaded once, not per frame.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    DEFAULT_MODEL_PATH,
    PERSON_CLASS_ID,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    get_default_device
)


@dataclass
class DetectionBox:
    """Represents a single detected person bounding box."""
    bbox_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int = PERSON_CLASS_ID

    @property
    def center(self) -> Tuple[float, float]:
        """Calculates centroid (cx, cy)."""
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        """Calculates bounding box area in pixels."""
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class FrameDetections:
    """Detection results for a single video frame."""
    frame_index: int
    timestamp_seconds: float
    boxes: List[DetectionBox] = field(default_factory=list)
    person_count: int = 0
    inference_time_ms: float = 0.0

    def __post_init__(self):
        self.person_count = len(self.boxes)


class PersonDetector:
    """
    Loads and runs YOLO11 person detection inference.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        device: Optional[str] = None
    ):
        self.model_path = Path(model_path).resolve()
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        
        # Standardize device: integer 0 for GPU, "cpu" for CPU
        if device is None:
            self.device = 0 if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
        elif str(device).lower() in ["cuda", "cuda:0", "0", "gpu"]:
            self.device = 0
        elif str(device).lower() in ["cpu"]:
            self.device = "cpu"
        else:
            self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLO11 weights not found at: {self.model_path}. "
                f"Please ensure '{self.model_path.name}' is present in the project directory."
            )

        # Load the model once into memory
        self.model = YOLO(str(self.model_path))

    def detect(self, frame_bgr: np.ndarray, frame_index: int = 0, timestamp: float = 0.0) -> FrameDetections:
        """
        Runs person detection on a single frame.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameDetections(frame_index=frame_index, timestamp_seconds=timestamp)

        with torch.no_grad():
            results = self.model.predict(
                source=frame_bgr,
                classes=[PERSON_CLASS_ID],
                device=self.device,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                verbose=False
            )

        boxes: List[DetectionBox] = []
        inf_time = 0.0

        if results and len(results) > 0:
            res = results[0]
            if hasattr(res, "speed") and res.speed:
                inf_time = sum(res.speed.values())

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy_tensor = res.boxes.xyxy.cpu().numpy()
                conf_tensor = res.boxes.conf.cpu().numpy()

                for box_coords, conf in zip(xyxy_tensor, conf_tensor):
                    boxes.append(
                        DetectionBox(
                            bbox_xyxy=(
                                float(box_coords[0]),
                                float(box_coords[1]),
                                float(box_coords[2]),
                                float(box_coords[3])
                            ),
                            confidence=float(conf),
                            class_id=PERSON_CLASS_ID
                        )
                    )

        return FrameDetections(
            frame_index=frame_index,
            timestamp_seconds=timestamp,
            boxes=boxes,
            inference_time_ms=inf_time
        )

    def clean_memory(self):
        """Releases cached GPU memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
