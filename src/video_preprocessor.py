"""
Video Preprocessing and Integrity Verification Module.

Handles:
- Video file inspection (codec, resolution, fps, duration, stream layout).
- Decoding capability verification and corruption detection.
- Handling of problematic codecs (e.g., MJPEG AVI decoding errors like PICT0009.AVI).
- Normalization / remuxing via FFmpeg when needed.
- Clear reporting of input status: VALID, PARTIALLY_RECOVERABLE, or CORRUPTED_UNRECOVERABLE.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple
import json
import os
import subprocess
import cv2

try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = "ffmpeg"

from config import SUPPORTED_VIDEO_EXTENSIONS, TEMP_DIR, FFMPEG_TIMEOUT_SECONDS


@dataclass
class VideoValidationReport:
    """Detailed summary of video inspection and decoding integrity."""
    file_path: str
    file_name: str
    file_size_bytes: int
    extension: str
    status: str  # "VALID", "PARTIALLY_RECOVERABLE", "CORRUPTED_UNRECOVERABLE"
    is_readable: bool = False
    codec: str = "unknown"
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_seconds: float = 0.0
    reported_frames: int = 0
    verified_decodable_sample_count: int = 0
    is_partially_corrupted: bool = False
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    normalized_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_size_mb": round(self.file_size_bytes / (1024 * 1024), 2),
            "extension": self.extension,
            "status": self.status,
            "is_readable": self.is_readable,
            "codec": self.codec,
            "resolution": f"{self.width}x{self.height}" if self.width and self.height else "N/A",
            "fps": round(self.fps, 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "reported_frames": self.reported_frames,
            "is_partially_corrupted": self.is_partially_corrupted,
            "error_message": self.error_message,
            "warnings": self.warnings,
            "normalized_path": self.normalized_path
        }


class VideoPreprocessor:
    """
    Inspects, validates, and prepares video files for inference.
    Protects the pipeline from decoding crashes and unreadable frames.
    """

    def __init__(self, ffmpeg_exe: str = FFMPEG_EXE):
        self.ffmpeg = ffmpeg_exe

    def inspect_file(self, video_path: str | Path, quick_decode_frames: int = 30) -> VideoValidationReport:
        """
        Inspect video container, stream metadata, and test read decodability.
        Does not load entire video into RAM.
        """
        path = Path(video_path).resolve()

        if not path.exists():
            return VideoValidationReport(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=0,
                extension=path.suffix.lower(),
                status="CORRUPTED_UNRECOVERABLE",
                is_readable=False,
                error_message=f"File not found: {path}"
            )

        file_size = path.stat().st_size
        ext = path.suffix.lower()

        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            return VideoValidationReport(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=file_size,
                extension=ext,
                status="CORRUPTED_UNRECOVERABLE",
                is_readable=False,
                error_message=f"Unsupported format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
            )

        warnings: List[str] = []
        codec = "unknown"
        width = 0
        height = 0
        fps = 0.0
        duration = 0.0
        reported_frames = 0

        # Step 1: Probe metadata via FFmpeg
        probe_info = self._probe_with_ffmpeg(path)
        if probe_info:
            codec = probe_info.get("codec", "unknown")
            width = probe_info.get("width", 0)
            height = probe_info.get("height", 0)
            fps = probe_info.get("fps", 0.0)
            duration = probe_info.get("duration", 0.0)

        # Step 2: Open with OpenCV to check native cv2 support
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return VideoValidationReport(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=file_size,
                extension=ext,
                status="CORRUPTED_UNRECOVERABLE",
                is_readable=False,
                codec=codec,
                error_message="OpenCV VideoCapture failed to open container. Codec may be missing or file corrupted."
            )

        # Extract OpenCV properties
        cv_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cv_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cv_fps = cap.get(cv2.CAP_PROP_FPS)
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        width = width or cv_width
        height = height or cv_height
        if fps <= 0.0 and cv_fps > 0:
            fps = cv_fps
        if duration <= 0.0 and fps > 0 and reported_frames > 0:
            duration = reported_frames / fps

        # Step 3: Test decodability of initial frames
        decoded_count = 0
        decode_error_encountered = False

        for _ in range(quick_decode_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                decode_error_encountered = True
                break
            decoded_count += 1

        cap.release()

        # Step 4: Evaluate status and potential corruption
        is_partially_corrupted = False
        status = "VALID"

        if decoded_count == 0:
            status = "CORRUPTED_UNRECOVERABLE"
            return VideoValidationReport(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=file_size,
                extension=ext,
                status=status,
                is_readable=False,
                codec=codec,
                width=width,
                height=height,
                fps=fps,
                duration_seconds=duration,
                reported_frames=reported_frames,
                error_message="Failed to decode any frames. Container may be completely corrupted or empty."
            )

        # Check for known MJPEG AVI or truncated stream conditions
        if ext == ".avi" and "mjpeg" in codec.lower():
            is_partially_corrupted = True
            status = "PARTIALLY_RECOVERABLE"
            warnings.append("MJPEG AVI detected: stream may contain decoding errors. Stream recovery active.")

        if decode_error_encountered and reported_frames > decoded_count and decoded_count < quick_decode_frames:
            is_partially_corrupted = True
            status = "PARTIALLY_RECOVERABLE"
            warnings.append(
                f"Decoding stream stopped prematurely after {decoded_count} frames despite reporting {reported_frames} frames."
            )

        if fps <= 0.0:
            fps = 25.0  # Safe fallback frame rate
            warnings.append("Video reported invalid FPS; using default fallback 25.0 FPS.")

        return VideoValidationReport(
            file_path=str(path),
            file_name=path.name,
            file_size_bytes=file_size,
            extension=ext,
            status=status,
            is_readable=True,
            codec=codec,
            width=width,
            height=height,
            fps=fps,
            duration_seconds=duration,
            reported_frames=reported_frames,
            verified_decodable_sample_count=decoded_count,
            is_partially_corrupted=is_partially_corrupted,
            warnings=warnings
        )

    def normalize_video(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
        target_fps: Optional[float] = None
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Attempts to transcode/normalize a damaged or non-standard video into standard H.264 MP4.
        Uses imageio-ffmpeg with error-resilience flags (-err_detect ignore_err).
        Returns: (success: bool, output_path: str, error_message: Optional[str])
        """
        in_path = Path(input_path).resolve()
        if not in_path.exists():
            return False, "", f"Source video not found: {in_path}"

        if output_path is None:
            output_path = TEMP_DIR / f"normalized_{in_path.stem}.mp4"
        else:
            output_path = Path(output_path).resolve()

        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.ffmpeg,
            "-y",                     # Overwrite output
            "-err_detect", "ignore_err", # Ignore minor decoding corruptions
            "-i", str(in_path),
            "-c:v", "libx264",
            "-preset", "ultrafast",   # Fast normalization
            "-crf", "23",
            "-pix_fmt", "yuv420p"     # Maximally compatible pixel format for OpenCV/browsers
        ]

        if target_fps and target_fps > 0:
            cmd.extend(["-r", str(target_fps)])

        # Strip audio to avoid audio sync corruption in drone/security footage
        cmd.extend(["-an", str(output_path)])

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=FFMPEG_TIMEOUT_SECONDS * 4,
                check=False
            )
            if output_path.exists() and output_path.stat().st_size > 1000:
                return True, str(output_path), None
            else:
                err = result.stderr[-1000:] if result.stderr else "Unknown ffmpeg error"
                return False, "", f"Normalization failed: {err}"
        except subprocess.TimeoutExpired:
            return False, "", "FFmpeg normalization timed out."
        except Exception as e:
            return False, "", f"Exception during normalization: {str(e)}"

    def _probe_with_ffmpeg(self, path: Path) -> dict:
        """Runs ffmpeg to parse codec, resolution, and stream metadata."""
        info = {}
        try:
            cmd = [self.ffmpeg, "-hide_banner", "-i", str(path)]
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=FFMPEG_TIMEOUT_SECONDS,
                check=False
            )
            output = res.stderr

            # Parse video stream line, e.g. "Stream #0:0: Video: h264 (High), yuv420p, 1920x1080 [SAR 1:1 DAR 16:9], 29.97 fps"
            for line in output.splitlines():
                line_lower = line.lower()
                if "stream #" in line_lower and "video:" in line_lower:
                    parts = line.split("Video:")[1].split(",")
                    if len(parts) > 0:
                        info["codec"] = parts[0].strip().split()[0]
                    for part in parts:
                        part_str = part.strip()
                        # Match resolution like 1920x1080
                        if "x" in part_str and not info.get("width"):
                            dims = part_str.split()[0].split("x")
                            if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                                info["width"] = int(dims[0])
                                info["height"] = int(dims[1])
                        # Match fps like 29.97 fps or 30 fps
                        if "fps" in part_str:
                            try:
                                fps_val = float(part_str.split("fps")[0].strip())
                                info["fps"] = fps_val
                            except ValueError:
                                pass

                # Parse Duration, e.g. "Duration: 00:01:23.45, start: 0.000000, bitrate: 5432 kb/s"
                if "duration:" in line_lower:
                    try:
                        dur_str = line.split("Duration:")[1].split(",")[0].strip()
                        h, m, s = dur_str.split(":")
                        info["duration"] = float(h) * 3600 + float(m) * 60 + float(s)
                    except Exception:
                        pass
        except Exception:
            pass
        return info
