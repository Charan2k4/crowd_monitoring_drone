"""
Multi-Object Tracking Module for Person Association.

Features:
- Associates detected people across sampled frames using ByteTrack.
- Assigns persistent track IDs over time.
- Extracts bounding boxes, track IDs, and confidences for downstream unique-person estimation.
- Generates annotated visualization frames displaying active track IDs.
- Bulletproof dependency handling: verifies 'lap' and provides SciPy-based linear assignment fallback shim.
- Robust device mapping (GPU device 0 or CPU).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
import importlib
import sys
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    DEFAULT_MODEL_PATH,
    PERSON_CLASS_ID,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_TRACKER_TYPE
)
from src.device_manager import DeviceManager


def patch_ultralytics_lap_check():
    """
    Prevents Ultralytics from repeatedly running 'pip install lap>=0.5.12'
    in a background subprocess when lap C-extension is incompatible with NumPy 2.x.
    """
    try:
        import ultralytics.utils.checks as checks
        orig_check = getattr(checks, "check_requirements", None)
        if orig_check and not getattr(checks, "_lap_patched", False):
            def _silent_check(requirements, exclude=(), install=True, cmds=""):
                if isinstance(requirements, str) and "lap" in requirements.lower():
                    return True
                if isinstance(requirements, (list, tuple)):
                    filtered = [r for r in requirements if "lap" not in str(r).lower()]
                    if not filtered:
                        return True
                    return orig_check(filtered, exclude=exclude, install=install, cmds=cmds)
                return orig_check(requirements, exclude=exclude, install=install, cmds=cmds)

            checks.check_requirements = _silent_check
            checks._lap_patched = True
    except Exception:
        pass


def ensure_linear_assignment_available():
    """
    Ensures that a linear assignment solver (lap or scipy fallback) is available in sys.modules.
    Prevents 'No module named lap' crashes and eliminates pip AutoUpdate loops in Ultralytics ByteTrack.
    """
    importlib.invalidate_caches()

    # Apply Ultralytics patch to prevent repeated pip subprocesses
    patch_ultralytics_lap_check()

    # 1. Check if native lap is actually functional (verify C-extension compatibility with NumPy)
    try:
        import lap
        if hasattr(lap, "lapjv"):
            # Test run on dummy matrix to verify C-extension executes without ABI failure
            test_mat = np.zeros((1, 1), dtype=float)
            lap.lapjv(test_mat)
            return True, "native lap"
    except Exception:
        # If native lap raised ABI / C-extension error (e.g. NumPy 2.x vs 1.x), purge from sys.modules
        if "lap" in sys.modules:
            del sys.modules["lap"]

    # 2. Check if lapx is importable and functional
    try:
        import lapx as lap
        if hasattr(lap, "lapjv"):
            sys.modules["lap"] = lap
            return True, "lapx alias"
    except Exception:
        if "lap" in sys.modules:
            del sys.modules["lap"]

    # 3. Fallback: Provide a high-performance drop-in shim using scipy.optimize.linear_sum_assignment
    try:
        from scipy.optimize import linear_sum_assignment
        import types

        class LapShim(types.ModuleType):
            """Drop-in shim for lap.lapjv using SciPy linear_sum_assignment."""
            __version__ = "0.5.13"
            __file__ = "scipy_shim"

            @staticmethod
            def lapjv(cost, extend_cost=True, cost_limit=float("inf"), return_cost=True):
                cost_mat = np.asarray(cost, dtype=float)
                n, m = cost_mat.shape
                x = np.full(n, -1, dtype=int)
                y = np.full(m, -1, dtype=int)
                if n == 0 or m == 0:
                    return (0.0, x, y) if return_cost else (x, y)

                r_idx, c_idx = linear_sum_assignment(cost_mat)
                total_cost = 0.0
                for r, c in zip(r_idx, c_idx):
                    if cost_mat[r, c] <= cost_limit:
                        x[r] = c
                        y[c] = r
                        total_cost += cost_mat[r, c]

                if return_cost:
                    return float(total_cost), x, y
                return x, y

        shim_module = LapShim("lap")
        shim_module.lapjv = LapShim.lapjv
        shim_module.__version__ = "0.5.13"
        sys.modules["lap"] = shim_module
        return True, "scipy fallback shim"
    except Exception as e:
        return False, f"Failed to initialize linear assignment: {e}"


# Run check and patch on module import
_lap_ok, _lap_source = ensure_linear_assignment_available()


@dataclass
class TrackedPerson:
    """Represents a person associated with a track ID in a single frame."""
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    frame_index: int
    timestamp_seconds: float

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class FrameTrackingResult:
    """Tracking results for a single sampled frame."""
    frame_index: int
    timestamp_seconds: float
    tracked_persons: List[TrackedPerson] = field(default_factory=list)
    annotated_frame: Optional[np.ndarray] = None
    active_count: int = 0

    def __post_init__(self):
        self.active_count = len(self.tracked_persons)


class PersonTracker:
    """
    Manages temporal multi-object tracking across sequential video frames.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        tracker_type: str = DEFAULT_TRACKER_TYPE,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        device: Optional[Union[int, str]] = None
    ):
        self.model_path = Path(model_path).resolve()
        self.tracker_type = tracker_type
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

        # Standardize device: integer 0 for GPU, "cpu" for CPU
        if device is None:
            dev_info = DeviceManager.get_device_info()
            self.device: Union[int, str] = dev_info.ultralytics_device
        elif str(device).lower() in ["cuda", "cuda:0", "0", "gpu"]:
            self.device = 0
        elif str(device).lower() in ["cpu"]:
            self.device = "cpu"
        else:
            self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        # Ensure linear assignment solver is ready before initializing model
        ensure_linear_assignment_available()

        # Initialize YOLO model for tracking (cached once)
        self.model = YOLO(str(self.model_path))
        self._is_initialized = False

    def reset(self):
        """
        Resets the internal tracker state when starting a new video stream.
        """
        try:
            if hasattr(self.model, "predictor") and self.model.predictor is not None:
                if hasattr(self.model.predictor, "trackers"):
                    for tracker in self.model.predictor.trackers:
                        if hasattr(tracker, "reset"):
                            tracker.reset()
        except Exception:
            pass
        self._is_initialized = False

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_seconds: float
    ) -> FrameTrackingResult:
        """
        Processes a sampled frame, associates detections with track IDs,
        and returns tracked person bounding boxes and annotated frame.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameTrackingResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                annotated_frame=frame_bgr
            )

        # Re-verify solver before inference
        ensure_linear_assignment_available()

        try:
            with torch.no_grad():
                results = self.model.track(
                    source=frame_bgr,
                    persist=True,
                    classes=[PERSON_CLASS_ID],
                    tracker=self.tracker_type,
                    device=self.device,
                    imgsz=self.imgsz,
                    conf=self.conf_threshold,
                    verbose=False
                )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() and self.imgsz > 640:
                # VRAM safety fallback for 4 GB GPUs (e.g. RTX 3050 Laptop)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.imgsz = 640
                with torch.no_grad():
                    results = self.model.track(
                        source=frame_bgr,
                        persist=True,
                        classes=[PERSON_CLASS_ID],
                        tracker=self.tracker_type,
                        device=self.device,
                        imgsz=self.imgsz,
                        conf=self.conf_threshold,
                        verbose=False
                    )
            elif "lap" in str(e).lower():
                ensure_linear_assignment_available()
                with torch.no_grad():
                    results = self.model.track(
                        source=frame_bgr,
                        persist=True,
                        classes=[PERSON_CLASS_ID],
                        tracker=self.tracker_type,
                        device=self.device,
                        imgsz=self.imgsz,
                        conf=self.conf_threshold,
                        verbose=False
                    )
            else:
                raise
        except ModuleNotFoundError as e:
            if "lap" in str(e).lower():
                # Emergency fallback: apply shim and retry once
                ensure_linear_assignment_available()
                with torch.no_grad():
                    results = self.model.track(
                        source=frame_bgr,
                        persist=True,
                        classes=[PERSON_CLASS_ID],
                        tracker=self.tracker_type,
                        device=self.device,
                        imgsz=self.imgsz,
                        conf=self.conf_threshold,
                        verbose=False
                    )
            else:
                raise

        tracked_persons: List[TrackedPerson] = []
        annotated_frame = None

        if results and len(results) > 0:
            res = results[0]
            # Ultralytics plot() renders bounding boxes and tracker IDs
            annotated_frame = res.plot()

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy_arr = res.boxes.xyxy.cpu().numpy()
                conf_arr = res.boxes.conf.cpu().numpy()

                # Tracker IDs may be None if ByteTrack hasn't confirmed the track yet
                if res.boxes.id is not None:
                    ids_arr = res.boxes.id.int().cpu().numpy()
                else:
                    ids_arr = [None] * len(xyxy_arr)

                for idx, (coords, conf, trk_id) in enumerate(zip(xyxy_arr, conf_arr, ids_arr)):
                    assigned_id = int(trk_id) if trk_id is not None else -(idx + 1)
                    
                    tracked_persons.append(
                        TrackedPerson(
                            track_id=assigned_id,
                            bbox_xyxy=(
                                float(coords[0]),
                                float(coords[1]),
                                float(coords[2]),
                                float(coords[3])
                            ),
                            confidence=float(conf),
                            frame_index=frame_index,
                            timestamp_seconds=timestamp_seconds
                        )
                    )

        if annotated_frame is None:
            annotated_frame = frame_bgr.copy()

        return FrameTrackingResult(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            tracked_persons=tracked_persons,
            annotated_frame=annotated_frame
        )
