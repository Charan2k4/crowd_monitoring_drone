"""
Results and Output Persistence Manager.

Features:
- Thread-safe and collision-free file naming (prevents videos from overwriting each other).
- Exports:
    1. Per-frame counts (CSV).
    2. Track summaries and duration metrics (CSV).
    3. Comprehensive execution report with model/telemetry metadata (JSON).
    4. Annotated MP4 video management.
- Discovery and loading of previously generated runs (including legacy prototype outputs).
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import json
import re
import csv
import pandas as pd

from config import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    ANNOTATED_DIR,
    OUTPUT_REPORTS_DIR
)
from src.unique_person_counter import UniqueCountingSummary
from src.location.location_schema import VideoGeographicSummary


def sanitize_filename(name: str) -> str:
    """Removes or replaces invalid Windows filename characters."""
    clean = re.sub(r'[<>:"/\\|?*]', '_', name)
    clean = clean.strip().replace(" ", "_")
    return clean or "video_output"


@dataclass
class SavedRunArtifacts:
    """Paths to all artifacts produced for a given run."""
    run_id: str
    video_name: str
    counts_csv: Optional[Path] = None
    tracks_csv: Optional[Path] = None
    report_json: Optional[Path] = None
    annotated_video: Optional[Path] = None
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "video_name": self.video_name,
            "counts_csv": str(self.counts_csv) if self.counts_csv else None,
            "tracks_csv": str(self.tracks_csv) if self.tracks_csv else None,
            "report_json": str(self.report_json) if self.report_json else None,
            "annotated_video": str(self.annotated_video) if self.annotated_video else None,
            "created_at": self.created_at
        }


class ResultsManager:
    """
    Manages saving and loading of counting analytics, CSVs, reports, and videos.
    """

    def __init__(self, base_output_dir: Path = OUTPUTS_DIR):
        self.base_dir = base_output_dir
        self.processed_dir = PROCESSED_DIR
        self.annotated_dir = ANNOTATED_DIR
        self.reports_dir = OUTPUT_REPORTS_DIR

        for d in [self.processed_dir, self.annotated_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def save_run_results(
        self,
        video_filename: str,
        counting_summary: UniqueCountingSummary,
        geo_summary: Optional[VideoGeographicSummary] = None,
        model_config: Optional[Dict[str, Any]] = None,
        annotated_video_path: Optional[Path] = None,
        processing_status: str = "COMPLETED"
    ) -> SavedRunArtifacts:
        """
        Saves all run deliverables with unique timestamped filenames.
        """
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_stem = sanitize_filename(Path(video_filename).stem)
        run_id = f"{safe_stem}_{timestamp_str}"

        # 1. Save Per-Frame Counts CSV
        counts_csv_path = self.processed_dir / f"{run_id}_counts.csv"
        with counts_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["frame_index", "timestamp_seconds", "instantaneous_count", "active_track_ids"],
                extrasaction="ignore"
            )
            writer.writeheader()
            for obs in counting_summary.frame_observations:
                writer.writerow(obs.to_dict())

        # 2. Save Tracks Summary CSV
        tracks_csv_path = self.processed_dir / f"{run_id}_tracks.csv"
        with tracks_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "track_id", "cluster_id", "first_seen_seconds", "last_seen_seconds",
                    "duration_seconds", "total_detections", "mean_confidence",
                    "ground_speed_px_s", "is_confirmed", "is_boundary_ingress"
                ],
                extrasaction="ignore"
            )
            writer.writeheader()
            for trk in counting_summary.track_records:
                if trk.track_id > 0:
                    writer.writerow(trk.to_dict())

        # 3. Save Master Summary JSON Report
        report_json_path = self.reports_dir / f"{run_id}_report.json"
        report_data = {
            "run_id": run_id,
            "source_video": video_filename,
            "created_at": datetime.now().isoformat(),
            "processing_status": processing_status,
            "counting_summary": counting_summary.to_dict(),
            "geographic_telemetry": geo_summary.to_dict() if geo_summary else VideoGeographicSummary().to_dict(),
            "model_configuration": model_config or {},
            "artifacts": {
                "counts_csv": str(counts_csv_path.name),
                "tracks_csv": str(tracks_csv_path.name),
                "annotated_video": str(annotated_video_path.name) if annotated_video_path else None
            }
        }

        with report_json_path.open("w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        return SavedRunArtifacts(
            run_id=run_id,
            video_name=video_filename,
            counts_csv=counts_csv_path,
            tracks_csv=tracks_csv_path,
            report_json=report_json_path,
            annotated_video=annotated_video_path,
            created_at=report_data["created_at"]
        )

    def list_all_runs(self) -> List[SavedRunArtifacts]:
        """
        Discovers all available runs (both structured JSON runs and legacy prototype CSVs).
        """
        runs: List[SavedRunArtifacts] = []
        discovered_run_ids = set()

        # Step A: Load JSON reports
        for json_path in sorted(self.reports_dir.glob("*_report.json"), reverse=True):
            try:
                with json_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                run_id = data.get("run_id", json_path.stem.replace("_report", ""))
                discovered_run_ids.add(run_id)

                counts_file = self.processed_dir / f"{run_id}_counts.csv"
                tracks_file = self.processed_dir / f"{run_id}_tracks.csv"
                video_name = data.get("source_video", run_id)

                video_file = None
                art_vid = data.get("artifacts", {}).get("annotated_video")
                if art_vid:
                    cand = self.annotated_dir / art_vid
                    if cand.exists():
                        video_file = cand

                runs.append(
                    SavedRunArtifacts(
                        run_id=run_id,
                        video_name=video_name,
                        counts_csv=counts_file if counts_file.exists() else None,
                        tracks_csv=tracks_file if tracks_file.exists() else None,
                        report_json=json_path,
                        annotated_video=video_file,
                        created_at=data.get("created_at", "")
                    )
                )
            except Exception:
                continue

        # Step B: Discover legacy outputs in root outputs/
        # (e.g. "Copy of 2025_1219_124930_033_counts.csv", "PICT0009_counts.csv")
        for csv_path in sorted(self.base_dir.glob("*_counts.csv"), reverse=True):
            stem = csv_path.stem.replace("_counts", "")
            if stem in discovered_run_ids:
                continue

            # Check matching video in base_dir or annotated_dir
            matching_vid = self.base_dir / f"{stem}_detected.mp4"
            if not matching_vid.exists():
                matching_vid = None

            runs.append(
                SavedRunArtifacts(
                    run_id=f"legacy_{stem}",
                    video_name=stem,
                    counts_csv=csv_path,
                    tracks_csv=None,
                    report_json=None,
                    annotated_video=matching_vid,
                    created_at="Legacy Run (Existing Prototype)"
                )
            )

        return runs
