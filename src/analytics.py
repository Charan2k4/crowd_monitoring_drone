"""
Crowd Analytics and Time-Series Computation Module.

Computes:
- Temporal crowd density moving averages.
- Peak timestamps and crowd surge analysis.
- Track duration distributions (distinguishing brief transit from lingering/standing individuals).
- Tabular data structures formatted for Streamlit visualization and exports.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

from src.unique_person_counter import FrameObservation, TrackRecord, UniqueCountingSummary


class CrowdAnalytics:
    """
    Computes statistical and analytical metrics from video counting results.
    """

    @staticmethod
    def observations_to_dataframe(observations: List[FrameObservation]) -> pd.DataFrame:
        """Converts frame observations into a structured pandas DataFrame."""
        if not observations:
            return pd.DataFrame(
                columns=["frame_index", "timestamp_seconds", "instantaneous_count", "active_track_ids"]
            )

        data = [obs.to_dict() for obs in observations]
        df = pd.DataFrame(data)

        # Compute rolling moving average (3-point window) for smoothing
        if len(df) >= 3:
            df["smoothed_count"] = df["instantaneous_count"].rolling(window=3, min_periods=1, center=True).mean()
        else:
            df["smoothed_count"] = df["instantaneous_count"]

        return df

    @staticmethod
    def tracks_to_dataframe(tracks: List[TrackRecord]) -> pd.DataFrame:
        """Converts track records into a formatted DataFrame for reporting."""
        if not tracks:
            return pd.DataFrame(
                columns=[
                    "track_id", "first_seen_seconds", "last_seen_seconds",
                    "duration_seconds", "total_detections", "mean_confidence",
                    "is_confirmed", "cluster_id"
                ]
            )

        data = [t.to_dict() for t in tracks if t.track_id > 0]
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values(by="first_seen_seconds", ascending=True).reset_index(drop=True)
        return df

    @staticmethod
    def compute_duration_histogram(tracks: List[TrackRecord]) -> pd.DataFrame:
        """Groups tracks into persistence buckets (e.g. <2s, 2-5s, 5-10s, >10s)."""
        confirmed = [t for t in tracks if t.track_id > 0 and t.is_confirmed]
        if not confirmed:
            return pd.DataFrame({"Duration Bracket": [], "Number of People": []})

        durations = [t.duration_seconds for t in confirmed]
        bins = [0, 2.0, 5.0, 15.0, 60.0, float("inf")]
        labels = ["< 2s (Passing)", "2s - 5s (Short Transit)", "5s - 15s (Medium)", "15s - 60s (Stationary)", "> 60s (Long Stay)"]

        categories = pd.cut(durations, bins=bins, labels=labels, right=False)
        counts = categories.value_counts().reset_index()
        counts.columns = ["Duration Bracket", "Number of People"]
        return counts
