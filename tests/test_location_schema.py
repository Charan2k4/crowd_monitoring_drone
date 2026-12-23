"""
Tests for Geographic Location and Telemetry Schemas.
"""

import unittest
from src.location.location_schema import LocationPoint, VideoGeographicSummary


class TestLocationSchema(unittest.TestCase):
    """Verifies coordinate validation, bounds checking, and schema serialization."""

    def test_missing_coordinates_default(self):
        """LocationPoint with None coordinates must be marked invalid with status 'missing'."""
        pt = LocationPoint()
        self.assertFalse(pt.validate())
        self.assertFalse(pt.is_valid)
        self.assertEqual(pt.validation_status, "missing")

    def test_valid_coordinates(self):
        """Valid WGS84 coordinates must validate to True."""
        pt = LocationPoint(latitude=37.7749, longitude=-122.4194)
        self.assertTrue(pt.validate())
        self.assertTrue(pt.is_valid)
        self.assertEqual(pt.validation_status, "valid")

    def test_out_of_bounds_coordinates(self):
        """Latitudes > 90 or < -90 and longitudes > 180 or < -180 must fail validation."""
        pt_bad_lat = LocationPoint(latitude=95.0, longitude=50.0)
        self.assertFalse(pt_bad_lat.validate())
        self.assertEqual(pt_bad_lat.validation_status, "out_of_bounds")

        pt_bad_lon = LocationPoint(latitude=40.0, longitude=200.0)
        self.assertFalse(pt_bad_lon.validate())
        self.assertEqual(pt_bad_lon.validation_status, "out_of_bounds")

    def test_zero_null_island_rejection(self):
        """Coordinates at (0.0, 0.0) should be flagged as unverified zero coordinates."""
        pt = LocationPoint(latitude=0.0, longitude=0.0)
        self.assertFalse(pt.validate())
        self.assertEqual(pt.validation_status, "unverified_zero_coordinates")

    def test_geo_summary_serialization(self):
        """VideoGeographicSummary must serialize cleanly to JSON-compatible dictionary."""
        summary = VideoGeographicSummary(
            has_geodata=False,
            telemetry_status="PENDING_TELEMETRY",
            primary_source="none"
        )
        d = summary.to_dict()
        self.assertFalse(d["has_geodata"])
        self.assertEqual(d["telemetry_status"], "PENDING_TELEMETRY")


if __name__ == "__main__":
    unittest.main()
