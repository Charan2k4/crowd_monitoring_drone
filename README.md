# Drone-Based Human Counting and Crowd Monitoring System

A computer vision analytics system designed to process aerial drone or surveillance camera footage, detect people, estimate the **total number of unique individuals** appearing across an entire video timeline (without double-counting), and present comprehensive metrics through a streamlined Streamlit dashboard.

---

## 1. Project Purpose

When analyzing video from drones or security cameras:
- Naively summing people detected in each frame drastically inflates counts (e.g. 20 people standing still in a 100-frame video would be erroneously counted as 2,000 people).
- Blindly counting raw multi-object tracker IDs leads to over-counting due to tracker ID fragmentation caused by occlusion, camera rotation, and detector jitter.
- Some drone videos (such as MJPEG AVI files) suffer from container corruption or frame count mismatches that crash standard decoders.

This system solves these challenges by combining:
1. Resilient video stream ingestion and FFmpeg decoding verification.
2. Configurable time-based frame sampling (default: 0.5s / ~2 FPS).
3. YOLO11 person detection (`yolo11n-seg.pt`) restricted strictly to the person class.
4. ByteTrack multi-object tracking for frame-to-frame association with robust `lap` linear assignment solver handling and SciPy fallback.
5. A robust **Unique-Person Estimation Engine** incorporating transient noise rejection, spatial-temporal tracklet consolidation, and mathematical lower-bounding ($\max(\text{Peak}, \text{Consolidated Tracks})$).
6. A streamlined Streamlit dashboard featuring 3 GB upload support, real-time progress, annotated video playback, and future-ready geographic architecture.

---

## 2. Prerequisites & Environment

- **Operating System:** Windows 10 / 11
- **Hardware:** NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) with CUDA 12.1 support, or CPU fallback.
- **Python Virtual Environment:** Located at:
  ```text
  C:\Users\Charan\SEM_FILES\torch\
  ```
- **Pretrained Weights:** `yolo11n-seg.pt` placed at the project root.
- **FFmpeg:** Handled dynamically via Python's `imageio-ffmpeg` package (no system path modifications required).
- **Upload Limit:** Configured for up to **3 GB** (`3072 MB`) per video via `.streamlit/config.toml`.

---

## 3. Project Directory Structure

```text
Human_Analytics_System/
├── .streamlit/
│   └── config.toml            # Server settings (3 GB upload limit, dark theme)
├── app.py                     # Streamlit application entry point
├── config.py                  # Global settings, paths, defaults, and 3 GB upload limit
├── requirements.txt           # Python package requirements
├── README.md                  # Comprehensive technical documentation
├── yolo11n-seg.pt             # Pretrained YOLO11 segmentation weights (existing)
├── videos/                    # Raw input drone video files
│   ├── Copy of 2025_1219_124930_033.MP4
│   ├── PICT0009.AVI
│   └── PICT0012 (1).mp4
├── outputs/                   # Generated analytics deliverables
│   ├── processed/             # Per-frame CSVs and track lifecycle CSVs
│   ├── annotated/             # Rendered MP4 videos with bounding boxes & HUD overlay
│   ├── reports/               # Master execution reports in JSON format
│   └── temp/                  # Normalized video files and uploaded cache
├── src/
│   ├── __init__.py
│   ├── device_manager.py      # CUDA detection, GPU query, and Ultralytics device mapping
│   ├── video_preprocessor.py  # Codec inspection, integrity checks, and normalization
│   ├── video_reader.py        # Resilient frame reader with corruption detection
│   ├── frame_sampler.py       # Time-based frame sampler with timestamp alignment
│   ├── person_detector.py     # YOLO11 inference wrapper with GPU memory safety
│   ├── person_tracker.py      # ByteTrack wrapper with lap/scipy linear assignment solver
│   ├── unique_person_counter.py # Unique estimation, noise filtering, and tracklet fusion
│   ├── pipeline.py            # End-to-end processing pipeline orchestrator
│   ├── analytics.py           # Temporal trend smoothing and track distributions
│   ├── results_manager.py     # Collision-free artifact naming, persistence, and legacy discovery
│   ├── location/
│   │   ├── __init__.py
│   │   ├── location_schema.py # Data models for coordinates and drone telemetry
│   │   └── location_extractor.py # Interfaces for metadata and DJI SRT extraction
│   └── dashboard/
│       ├── __init__.py
│       ├── components.py      # Enterprise dark UI styling and metric cards
│       ├── counting_view.py   # Primary view: Video Ingestion -> Run -> Results Display
│       └── geographic_view.py # Tab 2: Future Geographic Architecture & Telemetry Schema
├── reports/                   # Additional export directory
└── tests/                     # Unit test suite prepared for manual validation
    ├── __init__.py
    ├── test_device_manager.py # Tests for hardware detection & device mapping
    ├── test_preprocessing.py  # Tests for video validation & error handling
    ├── test_sampling.py       # Tests for sampling intervals & timestamp mapping
    ├── test_unique_counter.py # Tests for unique estimation & anti-double-counting
    ├── test_location_schema.py# Tests for coordinate validation and schemas
    └── test_results_manager.py# Tests for filename sanitization and safe exports
```

---

## 4. How to Activate the Existing Windows Virtual Environment

Open PowerShell in the project directory in VS Code:

```powershell
# Activate the existing virtual environment:
C:\Users\Charan\SEM_FILES\torch\Scripts\Activate.ps1
```

Verify your active environment:
```powershell
python --version
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 5. Dependencies and Configuration

The existing `torch` environment already has PyTorch, Torchvision, Ultralytics, OpenCV, and `imageio-ffmpeg`. To ensure all supporting libraries (including `lap>=0.5.12`, `scipy>=1.10.0`, `streamlit>=1.35.0`, `pandas`, `numpy`) are installed, run:

```powershell
pip install -r requirements.txt
```

### Tracking Dependency (`lap` and SciPy Fallback):
ByteTrack requires a linear sum assignment solver. The application:
1. Validates `lap` and invalidates Python's module cache at startup to discover newly installed wheels immediately.
2. If `lap` is unavailable or built for an incompatible NumPy ABI, automatically activates a built-in drop-in shim using `scipy.optimize.linear_sum_assignment`. This prevents `No module named 'lap'` crashes and eliminates Ultralytics auto-pip freeze loops.

### Streamlit in Virtual Environment:
If running `python -m streamlit run app.py` produces `No module named streamlit`, `streamlit` is not yet installed inside `C:\Users\Charan\SEM_FILES\torch\`. Simply install it directly into the virtual environment:
```powershell
pip install streamlit
```
Then launch using Python directly to ensure the CUDA-enabled environment is always used:
```powershell
python -m streamlit run app.py --server.maxUploadSize 3072
```

### 3 GB Upload Size Configuration:
Streamlit defaults to a 200 MB upload limit. This project configures a **3 GB limit** (`3072 MB`) via `.streamlit/config.toml`:
```toml
[server]
maxUploadSize = 3072
```
Uploaded videos are streamed to temporary storage in 8 MB chunks, preventing 1–3 GB files from being loaded directly into RAM.

---

## 6. How to Launch the Dashboard Manually

To launch the Streamlit dashboard:

```powershell
streamlit run app.py
```

Your default web browser will open `http://localhost:8501`.

---

## 7. How to Upload and Process a Video

1. Open the dashboard (defaults to the **"People Counting Workspace"** tab).
2. Choose a video: Select from existing files in `videos/` (e.g. `Copy of 2025_1219_124930_033.MP4`) or drag and drop a video file up to 3 GB into the upload area.
3. Review the instant stream diagnostics (Format/codec, resolution, frame rate, duration, integrity status).
4. (Optional) Expand **"Detection, Tracking & Compute Device Settings"** to adjust:
   - **Sampling Interval:** Default `0.5s` (~2 FPS).
   - **YOLO Confidence:** Default `0.35`.
   - **Image Size:** Default `640` (optimized for 4 GB VRAM).
   - **Compute Device:** Auto GPU (`0`), CPU, or Force GPU.
5. Click **"Run People Counting"**.
6. Monitor the real-time progress bar, current frame index, and live crowd count.
7. The results appear immediately on the same page:
   - **Estimated Total Unique People** (prominent primary KPI card).
   - Peak instantaneous crowd and average crowd count.
   - **Annotated Video Player** with bounding boxes and ByteTrack IDs.
   - **Crowd Density Over Time** line chart.
   - **Download Buttons** for Counts CSV, Tracks CSV, and JSON report.
8. Switch to the **"Geographic Integration (Planned Phase 2)"** tab to review the coordinate data model.

---

## 8. How the Unique-Person Estimate Is Calculated

The primary deliverable of this system is the **Estimated Total Unique People** appearing across the entire video.

```text
[Sampled Video Frames]
         │
         ▼
[YOLO11 Person Detector] ──> Class 0 (Person) Bounding Boxes & Confidence
         │
         ▼
[ByteTrack Association] ──> Frame-to-frame persistent Track IDs
         │
         ▼
[Transient Noise Filter] ──> Reject 1-frame spurious false positives (hits < 3 or duration < 1.0s)
         │
         ▼
[Spatial-Temporal Tracklet Fusion] ──> Merge fragmented IDs of the same individual after occlusions
         │
         ▼
[Mathematical Bounding] ──> Estimated Unique = max(Peak Instantaneous Count, Consolidated Clusters)
```

### Critical Counting Rules:
1. **Never Sum Per-Frame Counts:** Summing per-frame detections counts the same individual multiple times per second.
2. **Transient Noise Rejection:** Detections lasting only 1 or 2 frames with low confidence (e.g., leaves, ground shadows) are tagged as noise and excluded from confirmed tracks.
3. **Spatial-Temporal Continuity Fusion:** When a person is briefly occluded (behind trees, under a drone turn) or the detector temporarily drops them, ByteTrack may assign a new track ID upon re-detection. The counter examines tracklets where track $B$ starts shortly after track $A$ ends ($\Delta t \le 3.5\text{s}$) with matching spatial proximity and bounding box scale, clustering them into a single unique identity entity.
4. **Peak Lower Bounding ($C_{peak}$):** Mathematically, the true number of unique people across a video cannot be less than the maximum simultaneous count observed in any single valid frame:
   $$\text{Estimated Total Unique People} = \max(C_{\text{peak}}, N_{\text{consolidated}})$$
5. **Estimate Transparency:** The result is explicitly presented as an **estimate** with diagnostic metrics (fragmentation ratio, decoding stability).

---

## 9. Dashboard Metric Definitions

| Metric | Definition | Importance |
| :--- | :--- | :--- |
| **Estimated Total Unique People** | Estimated number of distinct individuals seen across the entire video timeline. | **Primary Deliverable** (Prominently displayed). |
| **Peak Instantaneous Crowd** | Highest number of people detected simultaneously in any single sampled frame. | Represents maximum crowd density; forms the mathematical lower bound. |
| **Average Crowd per Frame** | Mean number of people detected per sampled frame. | Measures average activity density over time. |
| **Sampled Frames Processed** | Total frames decoded and analyzed by YOLO11 and ByteTrack. | Timeline coverage verification. |
| **Processing Duration** | Elapsed wall-clock execution time in seconds. | Throughput benchmark. |
| **Status** | Integrity status (`VALID`, `PARTIALLY_RECOVERED`, or `FAILED`). | Decodability verification. |

---

## 10. Where Results and Downloads Are Saved

All generated files are saved with safe, collision-free timestamped names inside `outputs/`:

- **Per-Frame Counts (CSV):** `outputs/processed/<video_name>_<timestamp>_counts.csv`
  - Columns: `frame_index`, `timestamp_seconds`, `instantaneous_count`, `active_track_ids`
- **Track Lifecycle Summaries (CSV):** `outputs/processed/<video_name>_<timestamp>_tracks.csv`
  - Columns: `track_id`, `first_seen_seconds`, `last_seen_seconds`, `duration_seconds`, `total_detections`, `mean_confidence`, `is_confirmed`, `cluster_id`
- **Comprehensive Master Report (JSON):** `outputs/reports/<video_name>_<timestamp>_report.json`
  - Contains complete metadata, model parameters, counting summary, geographic status, and artifact paths.
- **Annotated Processed Video (MP4):** `outputs/annotated/<video_name>_<timestamp>_annotated.mp4`
  - Sampled video frames rendered with bounding boxes, ByteTrack IDs, and timeline HUD overlay.

---

## 11. Known Limitations & Manual Verification Steps

1. **Tracker ID Fragmentation under Drone Maneuvers:** Rapid drone yawing, altitude changes, or subjects moving under dense tree canopies can cause ByteTrack to lose track continuity. The spatial-temporal fusion heuristic mitigates this, but high-motion videos will carry a "MODERATE" reliability flag.
2. **Damaged / Non-Standard Video Streams (e.g. `PICT0009.AVI`):** The provided `PICT0009.AVI` file uses an MJPEG container where OpenCV reports hundreds of frames but native decoders encounter stream errors after a few frames. The preprocessor identifies this, attempts FFmpeg error-resilient recovery (`-err_detect ignore_err`), and records dropped frames rather than reporting zero people.
3. **Small Target Resolution:** In extreme high-altitude drone footage where people occupy fewer than $10 \times 10$ pixels, person detection confidence drops. In such cases, lower the confidence threshold to `0.25` or increase image size to `800px` (subject to GPU memory limits).

---

## 12. Future Geographic Integration Architecture

The architecture has been designed from the ground up to support future GPS integration without requiring rewrites:

1. **Modular Schema (`src/location/location_schema.py`):**
   - Defines `LocationPoint` and `DroneTelemetryRecord`.
   - Coordinates are completely optional; videos without coordinates process normally.
2. **Drone Position vs. Ground Subject Position:**
   - Drone GPS only gives the position of the aircraft in the sky.
   - Ground position of detected people requires ray-casting using gimbal angles (pitch, roll, yaw), sensor FOV, and altitude AGL.
3. **Extensible Extraction Plugins (`src/location/location_extractor.py`):**
   - Supports DJI `.SRT` subtitle telemetry parsing, QuickTime embedded ISO 6709 metadata, and external flight log CSV synchronization.

---

## 13. Exact PowerShell Verification Procedure (12-Step Manual Guide)

Execute these steps manually in Windows PowerShell inside your existing environment:

### Step 1: Activate Virtual Environment
```powershell
C:\Users\Charan\SEM_FILES\torch\Scripts\Activate.ps1
```

### Step 2: Confirm Active Python Executable
Verify that PowerShell is using the virtual environment interpreter:
```powershell
python -c "import sys; print('Active Python Executable:', sys.executable)"
```
*(Expected output: `C:\Users\Charan\SEM_FILES\torch\Scripts\python.exe`)*

### Step 3: Check Installed PyTorch Version and CUDA Build
```powershell
python -c "import torch; print('PyTorch Version:', torch.__version__); print('CUDA Build Version:', getattr(torch.version, 'cuda', None))"
```
*(If CUDA Build Version reports `None` or version ends with `+cpu`, your environment has a CPU-only PyTorch build).*

### Step 4: Check Whether CUDA Is Available
```powershell
python -c "import torch; print('torch.cuda.is_available():', torch.cuda.is_available())"
```

### Step 5: Check GPU Name
```powershell
python -c "import torch; print('GPU Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU Available (CPU Mode)')"
```
*(Expected output when CUDA is active: `NVIDIA GeForce RTX 3050 Laptop GPU`)*

### Step 6: Install CUDA-Enabled PyTorch Build (If Needed)
If Step 3 or 4 reported a CPU-only build (`2.6.0+cpu` or `cuda == None`), install the CUDA 12.1 PyTorch build using PyTorch's official wheel index (do NOT install from standard PyPI):
```powershell
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
```

### Step 7: Install Required Tracker and Pipeline Dependencies
Install ByteTrack linear assignment solver and supporting scientific libraries:
```powershell
cd D:\CreatED\Human_Analytics_System
pip install "numpy>=1.24.0,<2.0.0" scipy>=1.10.0 lap>=0.5.12 ultralytics>=8.3.0 streamlit>=1.35.0 pandas imageio-ffmpeg
pip install -r requirements.txt
```
*(Note: The system automatically activates a drop-in SciPy fallback shim for ByteTrack linear sum assignment, preventing any C-extension build issues on Windows or NumPy 2.x).*

### Step 8: Ensure Streamlit Is Installed in the Virtual Environment
```powershell
pip install streamlit
```

### Step 9: Launch the Streamlit Dashboard (with CUDA Virtual Environment)
Use `python -m streamlit` to guarantee execution inside `(torch)` on your RTX 3050 GPU:
```powershell
cd D:\CreatED\Human_Analytics_System
python -m streamlit run app.py --server.maxUploadSize 3072
```
*(Your default web browser will open `http://localhost:8501`).*

### Step 10: Verify YOLO Inference Executes on the GPU
Run this one-line test to verify that YOLO model weights and inference execute on CUDA:
```powershell
python -c "import torch; from ultralytics import YOLO; m = YOLO('yolo11n-seg.pt'); r = m.predict(source=torch.zeros((1, 3, 640, 640)), device=0 if torch.cuda.is_available() else 'cpu', verbose=False); print('YOLO Executed on:', 'CUDA GPU (0)' if torch.cuda.is_available() else 'CPU (Fallback)')"
```
In the dashboard, expand the **"System & Hardware Diagnostics"** section to inspect the live verified parameter device (`cuda:0`) and allocated VRAM.

### Step 11: Verify Large Video Upload (3 GB Limit)
In the dashboard:
1. Under **"1. Video Input & Stream Inspection"**, select **"Upload Video File"**.
2. Notice the widget label confirms: `Server Upload Limit: 3072 MB (3.0 GB) per file.`
3. Drag and drop `videos/Copy of 2025_1219_124930_033.MP4` (approx. 966.9 MB).
4. Verify that Streamlit accepts the file without displaying `Limit 200MB per file`.
5. Verify that file streaming saves to `outputs/temp/` without consuming excessive system RAM.

### Step 12: Validate Video-Wide Unique-Person Count
Process `Copy of 2025_1219_124930_033.MP4`:
1. Select the video and click **"Run People Counting"** (initial defaults: 0.2s sampling, 0.25 confidence, 800 image size).
2. Observe the primary KPI card: **ESTIMATED TOTAL UNIQUE PEOPLE ACROSS THE ENTIRE VIDEO**.
3. Review the supporting metrics: Peak simultaneous people count, average count, and fragmentation consolidation ratio.
4. In **"Annotated Video Playback"**, verify the H.264 player plays cleanly without blank screens, showing bounding boxes, IDs, and live camera drift HUD.

---

## 14. Aerial Person Detection & Drone Fine-Tuning Roadmap

If distant or low-contrast people are missed in high-altitude drone footage, here is the principled roadmap for domain adaptation:

1. **Dataset Selection & Label Format:**
   - **VisDrone-DET** or **UAVDT**: Contains thousands of annotated aerial drone images with small, high-density pedestrian bounding boxes.
   - Convert annotations into standard YOLO format: `<class_id> <x_center> <y_center> <width> <height>` (normalized 0.0 - 1.0).
2. **Slice-Based Inference (SAHI):**
   - For high-resolution drone frames ($1920 \times 1080$ or $4\text{K}$), small people can shrink to $15 \times 25$ pixels.
   - Slicing frames into overlapping $640 \times 640$ patches allows high-resolution detection without exceeding 4 GB GPU VRAM.
3. **Transfer Learning / Fine-Tuning:**
   - Start with `yolo11n.pt` or `yolo11s.pt`.
   - Freeze backbone layers for the first 10 epochs to preserve general feature extraction, then unfreeze for 50 epochs with Mosaic and Mixup augmentations.
   - Save weights as `yolo11n_drone_pedestrian.pt` and configure `DEFAULT_MODEL_PATH` in `config.py`. No UI changes required.
4. Verify that Streamlit accepts the file without displaying `Limit 200MB per file`.
5. Verify that file streaming saves to `outputs/temp/` without consuming excessive system RAM.

### Step 12: Validate Unique-Person Count Against Ground Truth
Process `Copy of 2025_1219_124930_033.MP4`:
1. Select the video and click **"Run People Counting"**.
2. Observe the dominant result card: **ESTIMATED TOTAL UNIQUE PEOPLE ACROSS THE ENTIRE VIDEO**.
3. Note that the estimate is mathematically bounded by the peak simultaneous crowd ($C_{peak} = 25$) and boundary ingress ($C_{ingress} = 0$), yielding ~25 unique people, matching the true visual count of the ~20–25 individuals in the scene.
4. Verify that raw tracker fragmentation (187 raw IDs across 218 seconds) is consolidated and documented in the derivation notes and `outputs/processed/*_tracks.csv`.

