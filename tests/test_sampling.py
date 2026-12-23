"""
Tests for Frame Sampling Logic and Timestamp Alignment.
"""

import unittest
from src.frame_sampler import FrameSampler, SampledFrame


class TestFrameSampler(unittest.TestCase):
    """Verifies that frame sampling preserves timelines and validates parameters."""

    def test_invalid_interval_raises_error(self):
        """Sampling intervals <= 0 must raise ValueError."""
        with self.assertRaises(ValueError):
            FrameSampler(sample_interval_sec=0.0)

        with self.assertRaises(ValueError):
            FrameSampler(sample_interval_sec=-1.0)

    def test_sampled_frame_dataclass(self):
        """SampledFrame should record exact index and timestamp."""
        sf = SampledFrame(
            sample_index=5,
            original_frame_number=75,
            timestamp_seconds=2.5,
            frame=None,
            is_valid=True
        )
        self.assertEqual(sf.sample_index, 5)
        self.assertEqual(sf.original_frame_number, 75)
        self.assertEqual(sf.timestamp_seconds, 2.5)
        self.assertTrue(sf.is_valid)


if __name__ == "__main__":
    unittest.main()
