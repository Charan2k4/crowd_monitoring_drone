"""
Geographic Location and Drone Telemetry Data Schema.

Architectural Design Notes:
1. Coordinates are completely OPTIONAL: Processing and counting succeed seamlessly without GPS.
2. Clear Separation: Differentiates Drone Platform Position from Ground Subject Coordinates.
   (A drone at lat 37.77, lon -122.41 at 100m altitude does not mean detected people are at that exact point;
    transforming drone GPS to ground coordinates requires gimbal angles, sensor FOV, and elevation mapping).
3. Ready for Multi-Source Ingestion: Embedded EXIF, DJI SRT subtitle telemetry, flight logs (CSV/KML), or OCR overlays.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class LocationPoint:
    """
    Represents an optional geographic coordinate at a specific video timestamp.
    """
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude_meters: Optional[float] = None
    timestamp_seconds: float = 0.0
    source: str = "none"  # "metadata", "srt_telemetry", "flight_log", "ocr_overlay", "none"
    is_valid: bool = False
    validation_status: str = "missing"  # "valid", "missing", "out_of_bounds", "unverified"
    horizontal_accuracy_m: Optional[float] = None

    def validate(self) -> bool:
        """Validates latitude and longitude against standard WGS84 bounds."""
        if self.latitude is None or self.longitude is None:
            self.is_valid = False
            self.validation_status = "missing"
            return False

        if -90.0 <= self.latitude <= 90.0 and -180.0 <= self.longitude <= 180.0:
            # Check for invalid (0,0) 'Null Island' defaults
            if abs(self.latitude) < 1e-6 and abs(self.longitude) < 1e-6:
                self.is_valid = False
                self.validation_status = "unverified_zero_coordinates"
                return False

            self.is_valid = True
            self.validation_status = "valid"
            return True

        self.is_valid = False
        self.validation_status = "out_of_bounds"
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_meters": self.altitude_meters,
            "timestamp_seconds": self.timestamp_seconds,
            "source": self.source,
            "is_valid": self.is_valid,
            "validation_status": self.validation_status,
            "horizontal_accuracy_m": self.horizontal_accuracy_m
        }


@dataclass
class DroneTelemetryRecord:
    """
    Telemetry frame recording the drone's position, orientation, and gimbal angle.
    Allows future ray-casting of bounding boxes onto real-world ground coordinates.
    """
    timestamp_seconds: float
    drone_location: LocationPoint
    gimbal_pitch_deg: Optional[float] = None
    gimbal_yaw_deg: Optional[float] = None
    drone_heading_deg: Optional[float] = None
    flight_speed_mps: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_seconds": self.timestamp_seconds,
            "drone_location": self.drone_location.to_dict(),
            "gimbal_pitch_deg": self.gimbal_pitch_deg,
            "gimbal_yaw_deg": self.gimbal_yaw_deg,
            "drone_heading_deg": self.drone_heading_deg,
            "flight_speed_mps": self.flight_speed_mps
        }


@dataclass
class VideoGeographicSummary:
    """
    Aggregate geographic profile for a video run.
    Integrates into the overall processing report.
    """
    has_geodata: bool = False
    telemetry_status: str = "PENDING_TELEMETRY"  # "PENDING_TELEMETRY", "AVAILABLE", "MISSING", "FAILED"
    primary_source: str = "none"
    center_latitude: Optional[float] = None
    center_longitude: Optional[float] = None
    bounding_box: Optional[Dict[str, float]] = None
    points_count: int = 0
    valid_points_count: int = 0
    integration_notes: str = (
        "Geographic integration architecture initialized. "
        "Awaiting employer flight log / telemetry stream specification."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_geodata": self.has_geodata,
            "telemetry_status": self.telemetry_status,
            "primary_source": self.primary_source,
            "center_latitude": self.center_latitude,
            "center_longitude": self.center_longitude,
            "bounding_box": self.bounding_box,
            "points_count": self.points_count,
            "valid_points_count": self.valid_points_count,
            "integration_notes": self.integration_notes
        }
