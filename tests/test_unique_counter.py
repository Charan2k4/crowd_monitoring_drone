"""
Tests for Tracking-Based Unique Person Estimation Logic.
"""

import unittest
from src.unique_person_counter import UniquePersonCounter
from src.person_tracker import FrameTrackingResult, TrackedPerson


class TestUniquePersonCounter(unittest.TestCase):
    """
    Verifies the mathematical bounding, tracklet consolidation,
    and anti-double-counting behavior.
    """

    def setUp(self):
        self.counter = UniquePersonCounter(
            min_track_hits=3,
            min_duration_sec=1.0,
            max_reid_gap_sec=2.0,
            max_spatial_dist_norm=0.2,
            frame_width=1920,
            frame_height=1080
        )

    def test_never_sums_per_frame_counts(self):
        """
        If 5 frames each show the exact same 3 people (track IDs 1, 2, 3),
        the total unique people must be 3, NOT 15 (5 frames * 3).
        """
        for frame_idx in range(5):
            ts = frame_idx * 0.5
            persons = [
                TrackedPerson(track_id=1, bbox_xyxy=(100, 100, 150, 200), confidence=0.8, frame_index=frame_idx, timestamp_seconds=ts),
                TrackedPerson(track_id=2, bbox_xyxy=(300, 100, 350, 200), confidence=0.85, frame_index=frame_idx, timestamp_seconds=ts),
                TrackedPerson(track_id=3, bbox_xyxy=(500, 100, 550, 200), confidence=0.9, frame_index=frame_idx, timestamp_seconds=ts)
            ]
            res = FrameTrackingResult(
                frame_index=frame_idx,
                timestamp_seconds=ts,
                tracked_persons=persons
            )
            self.counter.update(res)

        summary = self.counter.finalize()

        # Critical: Must NOT be 15
        self.assertEqual(summary.estimated_total_unique_people, 3)
        self.assertEqual(summary.peak_instantaneous_count, 3)
        self.assertEqual(summary.average_instantaneous_count, 3.0)

    def test_filters_transient_noise_detections(self):
        """
        A 1-frame false detection (e.g. shadow or leaf) with hits=1 must be filtered out,
        provided instantaneous peak is not violated.
        """
        # Frame 0: Persistent person 1 and spurious noise 99
        res0 = FrameTrackingResult(
            frame_index=0,
            timestamp_seconds=0.0,
            tracked_persons=[
                TrackedPerson(track_id=1, bbox_xyxy=(100, 100, 150, 200), confidence=0.8, frame_index=0, timestamp_seconds=0.0),
                TrackedPerson(track_id=99, bbox_xyxy=(800, 800, 850, 900), confidence=0.36, frame_index=0, timestamp_seconds=0.0)
            ]
        )
        self.counter.update(res0)

        # Frames 1 to 4: Only person 1 continues; track 99 disappears
        for f in range(1, 5):
            res = FrameTrackingResult(
                frame_index=f,
                timestamp_seconds=f * 0.5,
                tracked_persons=[
                    TrackedPerson(track_id=1, bbox_xyxy=(105, 100, 155, 200), confidence=0.8, frame_index=f, timestamp_seconds=f * 0.5)
                ]
            )
            self.counter.update(res)

        summary = self.counter.finalize()

        # Track 99 should NOT be marked confirmed
        trk99 = [t for t in summary.track_records if t.track_id == 99][0]
        self.assertFalse(trk99.is_confirmed)
        self.assertEqual(summary.confirmed_track_count, 1)

    def test_bounded_by_peak_instantaneous_count(self):
        """
        Estimated unique count must NEVER be less than the highest simultaneous count
        seen in any single frame.
        """
        # Frame with 10 people simultaneously
        persons = [
            TrackedPerson(track_id=i, bbox_xyxy=(i * 100, 100, i * 100 + 40, 200), confidence=0.7, frame_index=0, timestamp_seconds=0.0)
            for i in range(1, 11)
        ]
        self.counter.update(FrameTrackingResult(frame_index=0, timestamp_seconds=0.0, tracked_persons=persons))

        summary = self.counter.finalize()
        self.assertGreaterEqual(summary.estimated_total_unique_people, 10)
        self.assertEqual(summary.peak_instantaneous_count, 10)

    def test_spatial_temporal_tracklet_reassociation(self):
        """
        If Track 1 ends at t=1.0s and Track 2 starts at t=1.5s near the same location,
        the consolidation heuristic should cluster them into the same unique individual.
        """
        # Track 1 appears frames 0, 1, 2 (t=0.0 to 1.0)
        for f in range(3):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=1, bbox_xyxy=(200, 200, 250, 300), confidence=0.85, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        # Brief occlusion at t=1.5s (no detections)
        self.counter.update(FrameTrackingResult(frame_index=3, timestamp_seconds=1.5, tracked_persons=[]))

        # Track 2 emerges at t=2.0s, 2.5s, 3.0s nearby (210, 205)
        for f in range(4, 7):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=2, bbox_xyxy=(210, 205, 260, 305), confidence=0.85, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        summary = self.counter.finalize()

        # Both tracks confirmed
        self.assertEqual(summary.confirmed_track_count, 2)
        # But consolidated into 1 unique cluster!
        self.assertEqual(summary.consolidated_cluster_count, 1)
        self.assertEqual(summary.estimated_total_unique_people, 1)

    def test_strict_conflict_invariant_never_merges_cooccurring_tracks(self):
        """
        Two people walking side-by-side in frame 0 (Track 1 and Track 2) can NEVER
        be merged, even if Track 1 later ends and Track 2 remains near the same spot.
        """
        # Frame 0: Both tracks appear simultaneously close to each other
        self.counter.update(
            FrameTrackingResult(
                frame_index=0,
                timestamp_seconds=0.0,
                tracked_persons=[
                    TrackedPerson(track_id=1, bbox_xyxy=(200, 200, 250, 300), confidence=0.85, frame_index=0, timestamp_seconds=0.0),
                    TrackedPerson(track_id=2, bbox_xyxy=(210, 205, 260, 305), confidence=0.85, frame_index=0, timestamp_seconds=0.0)
                ]
            )
        )
        # Frames 1-3: Track 1 disappears; Track 2 continues
        for f in range(1, 4):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=2, bbox_xyxy=(210, 205, 260, 305), confidence=0.85, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        summary = self.counter.finalize()
        # Must retain 2 distinct unique clusters because they co-occurred in frame 0
        self.assertGreaterEqual(summary.estimated_total_unique_people, 2)
        self.assertEqual(summary.peak_instantaneous_count, 2)

    def test_tracklets_with_large_temporal_gap_not_merged(self):
        """
        If Track 1 ends at t=1.0s and Track 2 appears at t=20.0s (gap of 19s > max_reid_gap_sec),
        they must NOT be automatically merged.
        """
        for f in range(3):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=1, bbox_xyxy=(200, 200, 250, 300), confidence=0.9, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        # Large temporal gap: Next detection at t=20.0s
        for f in range(40, 43):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=2, bbox_xyxy=(200, 200, 250, 300), confidence=0.9, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        summary = self.counter.finalize()
        # With a 19s gap (exceeding self.counter.max_reid_gap_sec=2.0s), cluster count must be 2
        self.assertEqual(summary.consolidated_cluster_count, 2)
        self.assertEqual(summary.estimated_total_unique_people, 2)

    def test_failed_frame_decoding_reliability_flag(self):
        """
        Recording corrupted / skipped frames should be tracked and trigger
        cautious reliability reporting if severe.
        """
        for f in range(5):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=1, bbox_xyxy=(100, 100, 150, 200), confidence=0.8, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        # Simulate 15 corrupted frames
        for f in range(5, 20):
            self.counter.record_skipped_frame(frame_index=f, timestamp_seconds=f * 0.5)

        summary = self.counter.finalize()
        self.assertEqual(summary.skipped_or_corrupt_frames, 15)
        self.assertEqual(summary.reliability_level, "ESTIMATE_WITH_CAUTION")

    def test_empty_detection_results(self):
        """An empty video with no detections must finalize cleanly to 0 counts."""
        summary = self.counter.finalize()
        self.assertEqual(summary.estimated_total_unique_people, 0)
        self.assertEqual(summary.peak_instantaneous_count, 0)
        self.assertEqual(summary.average_instantaneous_count, 0.0)
        self.assertEqual(summary.raw_track_count, 0)

    def test_inconsistent_tracker_outputs_negative_ids_ignored(self):
        """
        Negative tracker IDs (unconfirmed detections) contribute to instantaneous
        frame counts, but are excluded from the persistent track database.
        """
        self.counter.update(
            FrameTrackingResult(
                frame_index=0,
                timestamp_seconds=0.0,
                tracked_persons=[
                    TrackedPerson(track_id=-1, bbox_xyxy=(100, 100, 150, 200), confidence=0.4, frame_index=0, timestamp_seconds=0.0),
                    TrackedPerson(track_id=-2, bbox_xyxy=(300, 100, 350, 200), confidence=0.42, frame_index=0, timestamp_seconds=0.0)
                ]
            )
        )
        summary = self.counter.finalize()
        self.assertEqual(summary.peak_instantaneous_count, 2)
        self.assertEqual(summary.raw_track_count, 0)

    def test_camera_motion_stabilized_reassociation(self):
        """
        A person is stationary on the ground at world coordinates (500, 500).
        Due to drone drift of 200 pixels, their raw image coordinates jump from (500, 500)
        to (700, 500). Camera ego-motion compensation maps both to stabilized (500, 500)
        and successfully merges Track 1 and Track 2.
        """
        # Frames 0-2: Drone has 0 drift. Track 1 at (500, 500)
        for f in range(3):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=1, bbox_xyxy=(480, 470, 520, 530), confidence=0.9, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                ),
                camera_offset=(0.0, 0.0)
            )

        # Drone drifts: camera shift dx = 200 (objects in image shift by +200)
        # Track 2 emerges at t=2.0s at image pixel (680, 470, 720, 530)
        for f in range(4, 7):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=2, bbox_xyxy=(680, 470, 720, 530), confidence=0.9, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                ),
                camera_offset=(200.0, 0.0)
            )

        summary = self.counter.finalize()
        self.assertEqual(summary.confirmed_track_count, 2)
        # Merged into 1 cluster thanks to camera stabilization
        self.assertEqual(summary.consolidated_cluster_count, 1)
        self.assertEqual(summary.estimated_total_unique_people, 1)

    def test_temporary_occlusion_and_loitering_recovery(self):
        """
        A person is tracked, temporarily occluded for 3.0 seconds, and re-appears.
        The system must merge the tracks rather than generating two unique individuals.
        """
        # Track 1 visible t=0.0 to 1.5
        for f in range(4):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=10, bbox_xyxy=(300, 300, 340, 380), confidence=0.88, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        # 3 seconds of occlusion (frames 4-9 have no detections)
        for f in range(4, 10):
            self.counter.update(
                FrameTrackingResult(frame_index=f, timestamp_seconds=f * 0.5, tracked_persons=[])
            )

        # Track 11 emerges at t=5.0s nearby (315, 310)
        for f in range(10, 14):
            self.counter.update(
                FrameTrackingResult(
                    frame_index=f,
                    timestamp_seconds=f * 0.5,
                    tracked_persons=[
                        TrackedPerson(track_id=11, bbox_xyxy=(315, 310, 355, 390), confidence=0.85, frame_index=f, timestamp_seconds=f * 0.5)
                    ]
                )
            )

        summary = self.counter.finalize()
        self.assertEqual(summary.confirmed_track_count, 2)
        self.assertEqual(summary.consolidated_cluster_count, 1)
        self.assertEqual(summary.estimated_total_unique_people, 1)


if __name__ == "__main__":
    unittest.main()
