"""
Geographical & Drone Telemetry Architecture Module.
Defines location models, validation schemas, and telemetry extraction interfaces.
"""

from src.location.location_schema import (
    LocationPoint,
    DroneTelemetryRecord,
    VideoGeographicSummary
)

__all__ = [
    "LocationPoint",
    "DroneTelemetryRecord",
    "VideoGeographicSummary"
]
