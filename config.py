"""
Global Configuration for Drone-Based Human Counting and Crowd Monitoring System.
Defines directory paths, model defaults, tracking heuristics, and hardware settings.
"""

from pathlib import Path
import os
import torch

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = PROJECT_ROOT / "videos"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Organized subdirectories in outputs
PROCESSED_DIR = OUTPUTS_DIR / "processed"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated"
OUTPUT_REPORTS_DIR = OUTPUTS_DIR / "reports"
TEMP_DIR = OUTPUTS_DIR / "temp"

# Ensure runtime directories exist
for directory in [OUTPUTS_DIR, REPORTS_DIR, PROCESSED_DIR, ANNOTATED_DIR, OUTPUT_REPORTS_DIR, TEMP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model configuration
DEFAULT_MODEL_NAME = "yolo11n-seg.pt"
DEFAULT_MODEL_PATH = PROJECT_ROOT / DEFAULT_MODEL_NAME
FALLBACK_MODEL_NAME = "yolo11n.pt"

# Supported video extensions
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}

# Frame sampling defaults (Initial evaluation: 0.2s for rich temporal continuity)
DEFAULT_SAMPLE_INTERVAL_SEC = 0.2   # Sample frame every 0.2s (5 FPS)
MIN_SAMPLE_INTERVAL_SEC = 0.1
MAX_SAMPLE_INTERVAL_SEC = 5.0

# Detection parameters
DEFAULT_CONFIDENCE_THRESHOLD = 0.25 # Lowered to 0.25 for small aerial drone targets
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_IMAGE_SIZE = 800            # Initial 800 with 640 fallback for 4 GB VRAM
FALLBACK_IMAGE_SIZE = 640
PERSON_CLASS_ID = 0                 # COCO class 0 = person

# Multi-object tracking (Drone-Optimized ByteTrack) parameters
DRONE_TRACKER_CONFIG = PROJECT_ROOT / "src" / "drone_bytetrack.yaml"
DEFAULT_TRACKER_TYPE = str(DRONE_TRACKER_CONFIG) if DRONE_TRACKER_CONFIG.exists() else "bytetrack.yaml"
DEFAULT_TRACK_HIGH_THRESH = 0.35
DEFAULT_TRACK_LOW_THRESH = 0.1
DEFAULT_NEW_TRACK_THRESH = 0.45
DEFAULT_TRACK_BUFFER = 60           # 60 frames buffer to survive drone occlusions and drift
DEFAULT_MATCH_THRESH = 0.70         # 0.70 matching threshold tuned for aerial perspective

# Unique-Person Estimation Heuristics
# 1. Noise filtering: reject transient noise persisting for fewer than MIN_TRACK_HITS sampled frames
MIN_TRACK_HITS = 2                  # At 0.2s sampling, 2 frames = 0.4s presence
MIN_TRACK_DURATION_SEC = 0.3        # Minimum temporal duration for a valid track

# 2. Tracklet Re-Association & Continuity Fusion:
# Compensates for drone camera ego-motion and loitering pedestrians
MAX_REID_GAP_SEC = 35.0             # Extended temporal association window for loitering / occlusion
MAX_REID_SPATIAL_DIST_NORM = 0.20   # Normalized distance in stabilized canvas space
MAX_BBOX_SCALE_RATIO = 2.5          # Max area ratio between re-associated boxes

# Upload Size Constraints (Streamlit Server Target: 3 GB)
MAX_UPLOAD_SIZE_MB = 3072
MAX_UPLOAD_SIZE_GB = 3.0

# Hardware & GPU Acceleration
def get_default_device() -> str:
    """Return 'cuda:0' if NVIDIA GPU with CUDA is available, otherwise 'cpu'."""
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda:0"
    except Exception:
        pass
    return "cpu"

def get_default_ultralytics_device():
    """Return integer 0 for Ultralytics CUDA inference, otherwise 'cpu'."""
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return 0
    except Exception:
        pass
    return "cpu"

DEVICE = get_default_device()

# Video Preprocessor & Decoder Settings
MAX_CORRUPTED_FRAMES_TOLERANCE = 100 # Stop processing if consecutive corrupt frames exceed this
FFMPEG_TIMEOUT_SECONDS = 30
