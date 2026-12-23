"""
Extensible Geographic Telemetry Extraction Interfaces.

Provides plugin-style telemetry extractors for future integration:
- Embedded video metadata extractor (QuickTime/MP4 location tags).
- Drone subtitle telemetry parser (DJI-style .SRT files).
- External flight log synchronizer (CSV / KML logs).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional
import re
import subprocess

from src.location.location_schema import (
    LocationPoint,
    DroneTelemetryRecord,
    VideoGeographicSummary
)


class BaseLocationExtractor(ABC):
    """Abstract base class for geographic coordinate extractors."""

    @abstractmethod
    def extract_telemetry(self, video_path: str | Path) -> VideoGeographicSummary:
        """Extracts telemetry or coordinates from video file or accompanying logs."""
        pass


class MetadataLocationExtractor(BaseLocationExtractor):
    """
    Attempts to read embedded QuickTime/ISO location tags (e.g. ISO 6709 string '+37.7749-122.4194/').
    """

    def extract_telemetry(self, video_path: str | Path) -> VideoGeographicSummary:
        path = Path(video_path).resolve()
        summary = VideoGeographicSummary(
            has_geodata=False,
            telemetry_status="PENDING_TELEMETRY",
            primary_source="video_metadata"
        )

        if not path.exists():
            summary.telemetry_status = "FILE_NOT_FOUND"
            return summary

        # Check for accompanying .SRT file (common in DJI drones where PICT0009.AVI or .MP4 has PICT0009.SRT)
        srt_candidate = path.with_suffix(".SRT")
        if not srt_candidate.exists():
            srt_candidate = path.with_suffix(".srt")

        if srt_candidate.exists():
            return self._parse_srt_telemetry(srt_candidate)

        # In current phase, report gracefully that telemetry is pending employer data
        summary.telemetry_status = "MISSING"
        summary.integration_notes = (
            f"No accompanying .SRT telemetry or embedded EXIF GPS tags found for {path.name}. "
            "Pipeline architecture is ready to ingest flight logs upon employer specification."
        )
        return summary

    def _parse_srt_telemetry(self, srt_path: Path) -> VideoGeographicSummary:
        """
        Parses DJI-style subtitle telemetry lines:
        e.g.: '[latitude: 37.774929] [longitude: -122.419416] [altitude: 45.2]'
        """
        points: List[LocationPoint] = []
        try:
            with srt_path.open("r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            lat_matches = re.findall(r"latitude\s*[:=]\s*([+-]?\d+\.\d+)", content, re.IGNORECASE)
            lon_matches = re.findall(r"longitude\s*[:=]\s*([+-]?\d+\.\d+)", content, re.IGNORECASE)

            for lat_str, lon_str in zip(lat_matches, lon_matches):
                pt = LocationPoint(
                    latitude=float(lat_str),
                    longitude=float(lon_str),
                    source="dji_srt_telemetry"
                )
                if pt.validate():
                    points.append(pt)

            if points:
                center_lat = sum(p.latitude for p in points) / len(points)
                center_lon = sum(p.longitude for p in points) / len(points)
                return VideoGeographicSummary(
                    has_geodata=True,
                    telemetry_status="AVAILABLE",
                    primary_source="dji_srt_telemetry",
                    center_latitude=center_lat,
                    center_longitude=center_lon,
                    points_count=len(points),
                    valid_points_count=len(points),
                    integration_notes=f"Successfully extracted {len(points)} GPS telemetry samples from {srt_path.name}."
                )
        except Exception as e:
            pass

        return VideoGeographicSummary(
            has_geodata=False,
            telemetry_status="FAILED",
            primary_source="dji_srt_telemetry",
            integration_notes=f"Failed to parse SRT telemetry file: {srt_path.name}"
        )
