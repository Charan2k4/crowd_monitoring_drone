"""
Frame Sampling Module for Drone Video Analysis.

Features:
- Configurable time-based frame sampling (e.g. sample every 0.5 seconds).
- Strict timeline alignment: maps each sampled frame directly to its video timestamp.
- Fast frame stepping: uses hardware/decoder fast grab to skip intermediate frames.
- Low memory footprint: processes one frame at a time for 4 GB VRAM compatibility.
"""

from dataclasses import dataclass
from typing import Generator, Optional
import numpy as np

from src.video_reader import ResilientVideoReader
from config import DEFAULT_SAMPLE_INTERVAL_SEC


@dataclass
class SampledFrame:
    """Represents a single sampled frame along with its timeline coordinates."""
    sample_index: int            # Ordinal index of the sample (0, 1, 2...)
    original_frame_number: int   # Raw frame index in original video stream (0, 15, 30...)
    timestamp_seconds: float     # Exact elapsed time in seconds from video start
    frame: np.ndarray            # Decoded BGR image matrix
    is_valid: bool = True
    error_message: Optional[str] = None


class FrameSampler:
    """
    Samples frames from a ResilientVideoReader at specified time intervals.
    """

    def __init__(self, sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC):
        if sample_interval_sec <= 0:
            raise ValueError(f"sample_interval_sec must be positive, got {sample_interval_sec}")
        self.sample_interval_sec = sample_interval_sec

    def sample(self, reader: ResilientVideoReader) -> Generator[SampledFrame, None, None]:
        """
        Generates sampled frames sequentially.
        Skips non-target frames efficiently using reader.grab_only().
        """
        if not reader.is_opened:
            raise RuntimeError("ResilientVideoReader must be opened before sampling.")

        fps = reader.fps if reader.fps > 0 else 25.0
        frame_step = max(1, int(round(fps * self.sample_interval_sec)))

        sample_idx = 0
        raw_frame_idx = 0

        while not reader.is_exhausted:
            target_frame_num = sample_idx * frame_step

            # Fast-forward to the target frame index if we are behind it
            while raw_frame_idx < target_frame_num and not reader.is_exhausted:
                if not reader.grab_only():
                    break
                raw_frame_idx += 1

            if reader.is_exhausted:
                break

            # Now read and decode the target sampled frame
            ok, frame, frame_num, timestamp = reader.read_next()
            raw_frame_idx = reader.frames_read

            if not ok or frame is None:
                # If we encountered a decoding failure at the target frame
                if reader.consecutive_failures > 5:
                    # Premature end or corrupted stream segment
                    break
                continue

            yield SampledFrame(
                sample_index=sample_idx,
                original_frame_number=frame_num,
                timestamp_seconds=round(timestamp, 3),
                frame=frame,
                is_valid=True
            )
            sample_idx += 1
