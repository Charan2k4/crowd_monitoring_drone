"""
Tests for Video Preprocessing, File Inspection, and Corruption Handling.
"""

import unittest
from pathlib import Path
from src.video_preprocessor import VideoPreprocessor, VideoValidationReport


class TestVideoPreprocessor(unittest.TestCase):
    """Verifies that the preprocessor correctly handles missing, corrupted, or unsupported inputs."""

    def setUp(self):
        self.preprocessor = VideoPreprocessor()

    def test_missing_input_file(self):
        """A non-existent video path must return status CORRUPTED_UNRECOVERABLE with is_readable=False."""
        report = self.preprocessor.inspect_file("non_existent_drone_video.mp4")
        self.assertEqual(report.status, "CORRUPTED_UNRECOVERABLE")
        self.assertFalse(report.is_readable)
        self.assertIn("File not found", report.error_message)

    def test_unsupported_file_extension(self):
        """Non-video extensions (e.g. .txt, .pdf) must be rejected immediately."""
        temp_file = Path("dummy_file.txt")
        temp_file.write_text("not a video")
        try:
            report = self.preprocessor.inspect_file(temp_file)
            self.assertEqual(report.status, "CORRUPTED_UNRECOVERABLE")
            self.assertFalse(report.is_readable)
            self.assertIn("Unsupported format", report.error_message)
        finally:
            if temp_file.exists():
                temp_file.unlink()

    def test_report_serialization(self):
        """Validation report must serialize cleanly to dictionary format."""
        report = VideoValidationReport(
            file_path="test.mp4",
            file_name="test.mp4",
            file_size_bytes=1048576,
            extension=".mp4",
            status="VALID",
            is_readable=True,
            codec="h264",
            width=1920,
            height=1080,
            fps=30.0,
            duration_seconds=10.0,
            reported_frames=300
        )
        d = report.to_dict()
        self.assertEqual(d["resolution"], "1920x1080")
        self.assertEqual(d["file_size_mb"], 1.0)
        self.assertEqual(d["fps"], 30.0)


if __name__ == "__main__":
    unittest.main()
