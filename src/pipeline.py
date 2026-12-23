"""
End-to-End Processing Pipeline Orchestrator.

Integrates:
1. Video Preprocessor & Decoder Verification
2. Resilient Frame Reader & Fast Frame Sampler
3. YOLO11 Person Tracker (ByteTrack)
4. Unique Person Estimator & Mathematical Bounder
5. Telemetry & Geographic Extractor
6. Annotated Video Writer with Live HUD
7. Results Persistence Layer
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Dict, Any
import time
import subprocess
import cv2

from config import (
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_TRACKER_TYPE,
    ANNOTATED_DIR,
    TEMP_DIR,
    get_default_device
)
from src.device_manager import DeviceManager
from src.video_preprocessor import VideoPreprocessor, VideoValidationReport, FFMPEG_EXE
from src.camera_motion import CameraMotionEstimator
from src.video_reader import ResilientVideoReader
from src.frame_sampler import FrameSampler
from src.person_tracker import PersonTracker
from src.unique_person_counter import UniquePersonCounter, UniqueCountingSummary
from src.location.location_extractor import MetadataLocationExtractor
from src.location.location_schema import VideoGeographicSummary
from src.results_manager import ResultsManager, SavedRunArtifacts, sanitize_filename
import torch


def transcode_to_browser_mp4(
    input_raw_path: Path,
    output_web_path: Path,
    ffmpeg_exe: str = FFMPEG_EXE
) -> bool:
    """
    Transcodes raw OpenCV mp4v video into browser-compatible H.264 (yuv420p + faststart).
    Resolves blank/black player issues in HTML5 video playback in Streamlit and modern browsers.
    """
    in_p = Path(input_raw_path).resolve()
    out_p = Path(output_web_path).resolve()

    if not in_p.exists() or in_p.stat().st_size < 100:
        return False

    out_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(in_p),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(out_p)
    ]

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
            check=False
        )
        if out_p.exists() and out_p.stat().st_size > 1000:
            in_p.unlink(missing_ok=True)
            return True
        else:
            # Fallback: rename raw if transcode failed
            in_p.replace(out_p)
            return True
    except Exception:
        if in_p.exists():
            in_p.replace(out_p)
            return True
        return False


@dataclass
class PipelineResult:
    """Final output bundle of the end-to-end counting pipeline."""
    status: str  # "COMPLETED", "PARTIALLY_RECOVERED", "FAILED"
    video_name: str
    counting_summary: Optional[UniqueCountingSummary]
    geo_summary: Optional[VideoGeographicSummary]
    saved_artifacts: Optional[SavedRunArtifacts]
    validation_report: VideoValidationReport
    processing_time_seconds: float
    error_message: Optional[str] = None
    model_device_verified: str = "Unknown"
    memory_stats: Optional[Dict[str, Any]] = None


class CountingPipeline:
    """
    Coordinates end-to-end execution of drone video ingestion,
    tracking, unique counting, and artifact generation.
    """

    def __init__(
        self,
        sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = DEFAULT_IMAGE_SIZE,
        device: Optional[Any] = None,
        save_annotated_video: bool = True
    ):
        self.sample_interval_sec = sample_interval_sec
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        
        # Standardize device: integer 0 for GPU, "cpu" for CPU
        if device is None:
            self.device = DeviceManager.get_device_info().ultralytics_device
        elif str(device).lower() in ["cuda", "cuda:0", "0", "gpu"]:
            self.device = 0 if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
        elif str(device).lower() in ["cpu"]:
            self.device = "cpu"
        else:
            self.device = device
            
        self.save_annotated_video = save_annotated_video

        self.preprocessor = VideoPreprocessor()
        self.location_extractor = MetadataLocationExtractor()
        self.results_manager = ResultsManager()

    def process_video(
        self,
        video_path: str | Path,
        progress_callback: Optional[Callable[[float, int, int, int, str], None]] = None
    ) -> PipelineResult:
        """
        Executes the full pipeline on the specified video.
        progress_callback signature:
            (progress_ratio: float, frame_index: int, instantaneous_count: int, running_unique: int, message: str)
        """
        start_time = time.time()
        path = Path(video_path).resolve()

        # Step 1: Preprocessing & Decoding Validation
        if progress_callback:
            progress_callback(0.02, 0, 0, 0, f"Inspecting and validating video: {path.name}...")

        validation = self.preprocessor.inspect_file(path)

        if validation.status == "CORRUPTED_UNRECOVERABLE":
            return PipelineResult(
                status="FAILED",
                video_name=path.name,
                counting_summary=None,
                geo_summary=None,
                saved_artifacts=None,
                validation_report=validation,
                processing_time_seconds=time.time() - start_time,
                error_message=validation.error_message or "Video could not be opened or decoded."
            )

        # Step 2: Initialize Location & Telemetry Ingestion
        geo_summary = self.location_extractor.extract_telemetry(path)

        # Step 3: Initialize Video Reader & Sampler
        input_target = path
        # If video is known to be partially corrupted or non-standard, attempt normalization
        if (validation.is_partially_corrupted or "mjpeg" in validation.codec.lower()) and validation.extension.lower() == ".avi":
            if progress_callback:
                progress_callback(0.05, 0, 0, 0, "Attempting stream recovery / normalization via FFmpeg...")
            ok_norm, norm_path, _ = self.preprocessor.normalize_video(path)
            if ok_norm:
                input_target = Path(norm_path)
                validation.normalized_path = norm_path

        reader = ResilientVideoReader(input_target, fallback_fps=validation.fps or 25.0)
        if not reader.open():
            return PipelineResult(
                status="FAILED",
                video_name=path.name,
                counting_summary=None,
                geo_summary=None,
                saved_artifacts=None,
                validation_report=validation,
                processing_time_seconds=time.time() - start_time,
                error_message="Failed to open resilient video stream."
            )

        sampler = FrameSampler(sample_interval_sec=self.sample_interval_sec)

        # Step 4: Initialize Tracker, Motion Estimator, and Unique Person Counter
        if progress_callback:
            progress_callback(0.08, 0, 0, 0, "Loading YOLO11 model and initializing ByteTrack...")

        tracker = PersonTracker(
            conf_threshold=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device
        )
        tracker.reset()
        model_verified_device = DeviceManager.verify_model_device(tracker.model)

        motion_estimator = CameraMotionEstimator()
        motion_estimator.reset()

        counter = UniquePersonCounter(
            frame_width=reader.width or 1920,
            frame_height=reader.height or 1080
        )

        # Step 5: Optional Annotated Video Writer
        video_writer = None
        annotated_path = None
        raw_annotated_path = None
        if self.save_annotated_video:
            safe_name = sanitize_filename(path.stem)
            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
            annotated_path = ANNOTATED_DIR / f"{safe_name}_{timestamp_str}_annotated.mp4"
            raw_annotated_path = TEMP_DIR / f"{safe_name}_{timestamp_str}_raw.mp4"

        # Frame Processing Loop
        total_expected_frames = max(1, reader.reported_frame_count)
        processed_samples = 0

        try:
            for sample in sampler.sample(reader):
                processed_samples += 1

                # 1. Estimate Camera Ego-Motion / Drift
                motion_step = motion_estimator.update(
                    frame_bgr=sample.frame,
                    frame_index=sample.original_frame_number,
                    timestamp_seconds=sample.timestamp_seconds
                )

                # 2. Multi-object tracking
                tracking_res = tracker.track_frame(
                    frame_bgr=sample.frame,
                    frame_index=sample.original_frame_number,
                    timestamp_seconds=sample.timestamp_seconds
                )

                # 3. Update unique counter with motion-stabilized detections
                counter.update(
                    tracking_res,
                    camera_offset=(motion_step.cumulative_x, motion_step.cumulative_y)
                )

                # 4. HUD Overlay onto Annotated Frame
                annotated_frame = tracking_res.annotated_frame
                if annotated_frame is not None:
                    # Draw Analytics Overlay Banner
                    h, w = annotated_frame.shape[:2]
                    cv2.rectangle(annotated_frame, (0, 0), (w, 55), (20, 20, 20), -1)
                    
                    text_line = (
                        f"Time: {sample.timestamp_seconds:.1f}s | "
                        f"People: {tracking_res.active_count} | "
                        f"Cam Drift: ({motion_step.cumulative_x:+.0f}, {motion_step.cumulative_y:+.0f})px | "
                        f"Sample: #{sample.sample_index}"
                    )
                    cv2.putText(
                        annotated_frame,
                        text_line,
                        (15, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.70,
                        (0, 255, 180),
                        2,
                        cv2.LINE_AA
                    )

                    # Initialize video writer on first sampled frame
                    if self.save_annotated_video and video_writer is None and raw_annotated_path is not None:
                        fps_out = max(1.0, 1.0 / self.sample_interval_sec)
                        video_writer = cv2.VideoWriter(
                            str(raw_annotated_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps_out,
                            (w, h)
                        )
                    if video_writer is not None:
                        video_writer.write(annotated_frame)

                # Send Progress updates
                if progress_callback:
                    # Estimate progress based on native frame position
                    progress_ratio = min(0.92, sample.original_frame_number / float(total_expected_frames))
                    running_unique = max(
                        len([obs.instantaneous_count for obs in counter.observations]),
                        len(counter.tracks)
                    )
                    progress_callback(
                        progress_ratio,
                        sample.original_frame_number,
                        tracking_res.active_count,
                        running_unique,
                        f"Processing frame {sample.original_frame_number} ({sample.timestamp_seconds:.1f}s)"
                    )

        finally:
            reader.release()
            if video_writer is not None:
                video_writer.release()

        # Step 5b: Transcode raw annotated video to browser-compatible H.264
        if self.save_annotated_video and raw_annotated_path and raw_annotated_path.exists():
            if progress_callback:
                progress_callback(0.94, 0, 0, 0, "Transcoding annotated video to browser-compatible H.264 MP4...")
            transcode_to_browser_mp4(raw_annotated_path, annotated_path)

        # Step 6: Finalize Unique Person Estimation & Analytics
        if progress_callback:
            progress_callback(0.96, 0, 0, 0, "Finalizing tracklet consolidation and computing unique person bounds...")

        counting_summary = counter.finalize()

        # Step 7: Persist Run Deliverables
        if progress_callback:
            progress_callback(0.98, 0, 0, 0, "Saving per-frame CSVs, track tables, and summary reports...")

        pipeline_status = "COMPLETED"
        if validation.is_partially_corrupted:
            pipeline_status = "PARTIALLY_RECOVERED"

        memory_stats = DeviceManager.get_memory_stats()
        model_config = {
            "sample_interval_seconds": self.sample_interval_sec,
            "confidence_threshold": self.conf_threshold,
            "image_size": self.imgsz,
            "device": self.device,
            "tracker": DEFAULT_TRACKER_TYPE,
            "model_device_verified": model_verified_device,
            "memory_stats": memory_stats
        }

        saved_artifacts = self.results_manager.save_run_results(
            video_filename=path.name,
            counting_summary=counting_summary,
            geo_summary=geo_summary,
            model_config=model_config,
            annotated_video_path=annotated_path if (annotated_path and annotated_path.exists()) else None,
            processing_status=pipeline_status
        )

        total_duration = time.time() - start_time

        if progress_callback:
            progress_callback(
                1.0,
                0,
                counting_summary.peak_instantaneous_count,
                counting_summary.estimated_total_unique_people,
                f"Processing complete: Estimated {counting_summary.estimated_total_unique_people} unique individuals."
            )

        return PipelineResult(
            status=pipeline_status,
            video_name=path.name,
            counting_summary=counting_summary,
            geo_summary=geo_summary,
            saved_artifacts=saved_artifacts,
            validation_report=validation,
            processing_time_seconds=total_duration,
            error_message=None,
            model_device_verified=model_verified_device,
            memory_stats=memory_stats
        )
