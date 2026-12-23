"""
Tests for Results Manager, Filename Sanitization, and Export Safety.
"""

import unittest
import time
from pathlib import Path
from src.results_manager import sanitize_filename, ResultsManager
from src.unique_person_counter import UniqueCountingSummary


class TestResultsManager(unittest.TestCase):
    """Verifies filename sanitization and result persistence safety."""

    def test_sanitize_filename_windows_illegal_chars(self):
        """Replaces illegal Windows characters < > : \" / \\ | ? * and spaces."""
        raw_name = 'Video:Drone/01*Test?<Flight>|"2025".MP4'
        clean = sanitize_filename(raw_name)

        # Prohibited characters must not be present
        for char in '<>:"/\\|?*':
            self.assertNotIn(char, clean)
        self.assertNotIn(" ", clean)

    def test_distinct_run_ids_avoid_overwrites(self):
        """Subsequent runs of the same video name must receive unique timestamped run IDs."""
        mgr = ResultsManager()

        summary1 = UniqueCountingSummary(
            estimated_total_unique_people=10,
            peak_instantaneous_count=8,
            peak_timestamp_seconds=2.0,
            average_instantaneous_count=5.0,
            total_sampled_frames=10,
            valid_frames_count=10,
            skipped_or_corrupt_frames=0,
            raw_track_count=12,
            confirmed_track_count=10,
            consolidated_cluster_count=10,
            fragmentation_ratio=1.2,
            reliability_level="HIGH",
            derivation_notes="Test Run"
        )

        res1 = mgr.save_run_results("test_video.mp4", summary1)
        time.sleep(0.002)
        res2 = mgr.save_run_results("test_video.mp4", summary1)

        # Artifact paths should be distinct
        self.assertNotEqual(str(res1.report_json), str(res2.report_json))
        self.assertNotEqual(str(res1.counts_csv), str(res2.counts_csv))

        # Cleanup test artifacts
        if res1.counts_csv and res1.counts_csv.exists():
            res1.counts_csv.unlink()
        if res1.tracks_csv and res1.tracks_csv.exists():
            res1.tracks_csv.unlink()
        if res1.report_json and res1.report_json.exists():
            res1.report_json.unlink()
        if res2.counts_csv and res2.counts_csv.exists():
            res2.counts_csv.unlink()
        if res2.tracks_csv and res2.tracks_csv.exists():
            res2.tracks_csv.unlink()
        if res2.report_json and res2.report_json.exists():
            res2.report_json.unlink()

    def test_save_tracks_csv_with_boundary_ingress(self):
        """Track records containing is_boundary_ingress must write to CSV without fieldnames errors."""
        from src.unique_person_counter import TrackRecord
        mgr = ResultsManager()

        rec = TrackRecord(
            track_id=1,
            first_seen_frame=0,
            last_seen_frame=5,
            first_seen_timestamp=0.0,
            last_seen_timestamp=2.5,
            hits=5,
            confidences=[0.85, 0.88],
            is_confirmed=True,
            is_boundary_ingress=True,
            cluster_id=1
        )

        summary = UniqueCountingSummary(
            estimated_total_unique_people=1,
            peak_instantaneous_count=1,
            peak_timestamp_seconds=0.0,
            average_instantaneous_count=1.0,
            total_sampled_frames=5,
            valid_frames_count=5,
            skipped_or_corrupt_frames=0,
            raw_track_count=1,
            confirmed_track_count=1,
            consolidated_cluster_count=1,
            confirmed_ingress_count=1,
            lower_bound_unique=1,
            upper_bound_unique=1,
            fragmentation_ratio=1.0,
            reliability_level="HIGH",
            derivation_notes="Boundary Ingress Test",
            track_records=[rec]
        )

        res = mgr.save_run_results("test_ingress_video.mp4", summary)
        self.assertTrue(res.tracks_csv.exists())

        # Verify column content
        content = res.tracks_csv.read_text(encoding="utf-8")
        self.assertIn("is_boundary_ingress", content)
        self.assertIn("True", content)

        # Cleanup
        if res.counts_csv and res.counts_csv.exists():
            res.counts_csv.unlink()
        if res.tracks_csv and res.tracks_csv.exists():
            res.tracks_csv.unlink()
        if res.report_json and res.report_json.exists():
            res.report_json.unlink()


if __name__ == "__main__":
    unittest.main()
