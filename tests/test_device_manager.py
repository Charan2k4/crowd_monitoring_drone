"""
Tests for Hardware Device Manager and CUDA Diagnostics.
"""

import unittest
from src.device_manager import DeviceManager, DeviceInfo


class TestDeviceManager(unittest.TestCase):
    """Verifies compute device query and Ultralytics device mapping."""

    def test_get_device_info_structure(self):
        """DeviceManager must return a valid DeviceInfo instance."""
        info = DeviceManager.get_device_info()
        self.assertIsInstance(info, DeviceInfo)
        self.assertIn(info.ultralytics_device, [0, "cpu"])
        self.assertIn(info.pytorch_device, ["cuda:0", "cpu"])
        self.assertIsInstance(info.status_summary, str)

    def test_resolve_ultralytics_device(self):
        """Standardizes user options to Ultralytics device arguments."""
        cpu_dev = DeviceManager.resolve_ultralytics_device("CPU (Fallback)")
        self.assertEqual(cpu_dev, "cpu")

        # Auto should return valid device
        auto_dev = DeviceManager.resolve_ultralytics_device("Auto")
        self.assertIn(auto_dev, [0, "cpu"])


if __name__ == "__main__":
    unittest.main()
