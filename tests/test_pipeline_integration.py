"""
Tests for Pipeline Components: Camera Motion Estimator and Web Video Transcoder.
"""

import unittest
from pathlib import Path
import numpy as np

from src.camera_motion import CameraMotionEstimator
from src.pipeline import transcode_to_browser_mp4


class TestPipelineIntegration(unittest.TestCase):
    """Verifies camera motion estimation and transcoding logic statically."""

    def test_camera_motion_estimator_first_frame(self):
        """First frame must initialize state with 0 displacement and 1.0 confidence."""
        estimator = CameraMotionEstimator()
        dummy_frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
        step = estimator.update(dummy_frame, frame_index=0, timestamp_seconds=0.0)

        self.assertEqual(step.dx, 0.0)
        self.assertEqual(step.dy, 0.0)
        self.assertEqual(step.cumulative_x, 0.0)
        self.assertEqual(step.cumulative_y, 0.0)
        self.assertEqual(step.confidence, 1.0)

    def test_camera_motion_stabilize_point(self):
        """Mapping point with cumulative offset translates coordinates correctly."""
        estimator = CameraMotionEstimator()
        estimator.cum_x = -150.0
        estimator.cum_y = 50.0

        stab_x, stab_y = estimator.stabilize_point(500.0, 300.0)
        self.assertEqual(stab_x, 350.0)
        self.assertEqual(stab_y, 350.0)

    def test_transcode_to_browser_mp4_handles_missing_file_gracefully(self):
        """Transcoder must return False on non-existent input without crashing."""
        non_existent = Path("non_existent_raw_video.mp4")
        out_target = Path("test_out.mp4")
        ok = transcode_to_browser_mp4(non_existent, out_target)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()

