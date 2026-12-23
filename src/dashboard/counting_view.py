"""
People Counting and Crowd Monitoring Dashboard View.

Implements the complete end-to-end user workflow:
1. Video Input: Choose local footage or upload up to 3 GB with chunk-based disk caching.
2. Processing Configuration: Collapsed expander for sampling, confidence, resolution, and hardware device.
3. Execution: Prominent 'Run People Counting' trigger with real-time frame progress and session-state caching.
4. Results: Visually dominant 'ESTIMATED TOTAL UNIQUE PEOPLE ACROSS THE ENTIRE VIDEO', peak/avg crowd metrics,
   annotated video playback, count-over-time trend, track table, and CSV/JSON downloads.
5. Diagnostics: Collapsible section for Python executable, PyTorch CUDA build, GPU VRAM stats, and tracker status.
6. Planned Features: Collapsible section for Phase 2 Geographic Telemetry Architecture.
"""

from pathlib import Path
import json
import time
import sys
import numpy as np
import pandas as pd
import streamlit as st
import torch

from config import (
    VIDEOS_DIR,
    TEMP_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IMAGE_SIZE,
    MAX_UPLOAD_SIZE_MB,
    MAX_UPLOAD_SIZE_GB,
    SUPPORTED_VIDEO_EXTENSIONS
)
from src.dashboard.components import (
    render_header,
    render_primary_kpi,
    render_supporting_kpi,
    render_empty_state
)
from src.device_manager import DeviceManager
from src.video_preprocessor import VideoPreprocessor
from src.pipeline import CountingPipeline
from src.results_manager import ResultsManager
from src.location.location_schema import LocationPoint, DroneTelemetryRecord


def render_counting_view():
    """Renders the primary People Counting workspace."""
    render_header(
        title="Drone Human Counting & Crowd Analytics",
        subtitle="Estimate unique individuals across video footage using YOLO11 detection and ByteTrack association."
    )

    results_mgr = ResultsManager()
    device_info = DeviceManager.get_device_info()

    # Query active Streamlit server upload limit
    active_server_limit_mb = st.config.get_option("server.maxUploadSize") or MAX_UPLOAD_SIZE_MB

    # =========================================================================
    # SECTION 1: VIDEO INPUT & STREAM INSPECTION
    # =========================================================================
    st.markdown('<div class="section-header">1. Video Input & Stream Inspection</div>', unsafe_allow_html=True)

    input_mode = st.radio(
        "Choose video source:",
        ["Select Existing Local Video", "Upload Video File"],
        horizontal=True,
        label_visibility="collapsed"
    )

    selected_video_path = None

    if input_mode == "Select Existing Local Video":
        local_files = sorted([
            p for p in VIDEOS_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ])
        if not local_files:
            st.warning("No video files detected in the `videos/` folder.")
        else:
            file_options = {
                f"{v.name} ({round(v.stat().st_size / (1024 * 1024), 1)} MB)": v
                for v in local_files
            }
            selected_label = st.selectbox(
                "Available Videos in Repository:",
                options=list(file_options.keys()),
                help="Select video footage stored in the project's videos/ directory."
            )
            selected_video_path = file_options[selected_label]

    else:
        # Show actual configured upload limit without contradictions
        if active_server_limit_mb >= 3000:
            st.caption(f"Server Upload Limit: **{active_server_limit_mb} MB (3.0 GB)** per file.")
        else:
            st.warning(
                f"**Streamlit Server Upload Limit:** Active limit is **{active_server_limit_mb} MB** (Target: 3,072 MB). "
                f"To upload files up to 3 GB, launch Streamlit with: `streamlit run app.py --server.maxUploadSize 3072`"
            )

        uploaded_file = st.file_uploader(
            f"Select drone video file (MP4, AVI, MOV, MKV — up to {int(active_server_limit_mb / 1024) if active_server_limit_mb >= 1024 else active_server_limit_mb} {'GB' if active_server_limit_mb >= 1024 else 'MB'}):",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help=f"Active Streamlit upload limit: {active_server_limit_mb} MB."
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.size
            max_bytes = active_server_limit_mb * 1024 * 1024
            if file_bytes > max_bytes:
                st.error(
                    f"File '{uploaded_file.name}' ({round(file_bytes / (1024**3), 2)} GB) "
                    f"exceeds the active server limit of {active_server_limit_mb} MB."
                )
            else:
                target_path = TEMP_DIR / uploaded_file.name
                
                # Chunk-based disk streaming (avoids keeping entire 1-3 GB file in RAM)
                if not target_path.exists() or target_path.stat().st_size != file_bytes:
                    with st.spinner("Caching uploaded video to temporary storage..."):
                        chunk_size = 8 * 1024 * 1024  # 8 MB chunks
                        with target_path.open("wb") as out_f:
                            while True:
                                chunk = uploaded_file.read(chunk_size)
                                if not chunk:
                                    break
                                out_f.write(chunk)
                
                selected_video_path = target_path
                st.success(f"Video uploaded successfully: `{uploaded_file.name}` ({round(file_bytes / (1024*1024), 1)} MB)")

    # Video stream metadata card (if video selected)
    val_report = None
    if selected_video_path and selected_video_path.exists():
        preprocessor = VideoPreprocessor()
        val_report = preprocessor.inspect_file(selected_video_path)

        d_col1, d_col2, d_col3, d_col4, d_col5 = st.columns(5)
        with d_col1:
            st.metric("File Size", f"{round(val_report.file_size_bytes / (1024*1024), 1)} MB")
        with d_col2:
            st.metric("Format / Codec", f"{val_report.extension.upper()} ({val_report.codec})")
        with d_col3:
            st.metric("Resolution", f"{val_report.width}x{val_report.height}" if val_report.width else "N/A")
        with d_col4:
            st.metric("Frame Rate", f"{val_report.fps:.2f} FPS")
        with d_col5:
            st.metric("Duration", f"{val_report.duration_seconds:.1f}s" if val_report.duration_seconds else "N/A")

        # Integrity Status Pill
        if val_report.status == "VALID":
            st.markdown('<span class="status-pill status-valid">STATUS: VALID</span> &mdash; Container and video frames verified decodable.', unsafe_allow_html=True)
        elif val_report.status == "PARTIALLY_RECOVERABLE":
            st.markdown('<span class="status-pill status-partial">STATUS: PARTIALLY RECOVERABLE</span> &mdash; Stream contains decoding errors. Error recovery active.', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="status-pill status-error">STATUS: UNRECOVERABLE</span> &mdash; {val_report.error_message}', unsafe_allow_html=True)

    # =========================================================================
    # SECTION 2: PROCESSING CONFIGURATION (COLLAPSED EXPANDER)
    # =========================================================================
    st.markdown('<div class="section-header">2. Processing Configuration</div>', unsafe_allow_html=True)

    with st.expander("Advanced Processing Configuration", expanded=False):
        c_col1, c_col2, c_col3 = st.columns(3)
        with c_col1:
            sample_interval = st.slider(
                "Sampling Interval (seconds)",
                min_value=0.1,
                max_value=2.0,
                value=float(DEFAULT_SAMPLE_INTERVAL_SEC),
                step=0.1,
                help="Interval between sampled frames (e.g. 0.5s = ~2 FPS)."
            )
        with c_col2:
            conf_thresh = st.slider(
                "YOLO Confidence Threshold",
                min_value=0.1,
                max_value=0.8,
                value=float(DEFAULT_CONFIDENCE_THRESHOLD),
                step=0.05,
                help="Minimum confidence threshold for person detections."
            )
        with c_col3:
            imgsz = st.selectbox(
                "Inference Resolution (Image Size)",
                options=[480, 640, 800, 960],
                index=2,
                help="800px captures distant aerial targets. Fall back to 640px if GPU VRAM (4 GB) requires it."
            )

        c_col4, c_col5 = st.columns(2)
        with c_col4:
            if device_info.is_cuda_available:
                device_options = [f"GPU (CUDA: {device_info.device_name})", "CPU (Fallback)"]
                selected_device_str = st.selectbox(
                    "Inference Device Selection:",
                    options=device_options,
                    index=0,
                    help=f"NVIDIA GPU available: {device_info.device_name}."
                )
                pipeline_device = 0 if "gpu" in selected_device_str.lower() else "cpu"
            else:
                st.selectbox(
                    "Inference Device Selection:",
                    options=["CPU Mode (GPU Unavailable)"],
                    index=0,
                    disabled=True,
                    help="PyTorch build is CPU-only. GPU acceleration cannot be selected."
                )
                pipeline_device = "cpu"
                st.warning(
                    f"**GPU acceleration unavailable:** {device_info.status_summary}. "
                    "PyTorch in this environment is a CPU-only build (`torch.version.cuda is None`). "
                    "See the Diagnostics section below for the command to install PyTorch with CUDA support."
                )
        with c_col5:
            st.caption(f"**Device Diagnostics:** {device_info.diagnostic_details}")

    # =========================================================================
    # SECTION 3: RUN PEOPLE COUNTING (PRIMARY BUTTON & SESSION STATE)
    # =========================================================================
    st.markdown('<div class="section-header">3. Run People Counting</div>', unsafe_allow_html=True)

    state_key = f"result_{selected_video_path.name}" if selected_video_path else None
    
    can_run = bool(selected_video_path and selected_video_path.exists() and (val_report is None or val_report.status != "CORRUPTED_UNRECOVERABLE"))
    run_clicked = st.button(
        "Run People Counting",
        type="primary",
        disabled=not can_run,
        help="Process video through YOLO11 person detection and ByteTrack association."
    )

    if run_clicked and selected_video_path:
        progress_bar = st.progress(0.0)
        status_box = st.empty()
        m_col1, m_col2 = st.columns(2)
        metric_inst = m_col1.empty()
        metric_unique = m_col2.empty()

        def on_progress(ratio, frame_num, inst_count, running_unique, msg):
            progress_bar.progress(min(1.0, max(0.0, ratio)))
            status_box.markdown(f"**Stage:** {msg}")
            metric_inst.metric("Instantaneous Count (Current Frame)", f"{inst_count} people")
            metric_unique.metric("Running Unique Estimate", f"{running_unique} people")

        pipeline = CountingPipeline(
            sample_interval_sec=sample_interval,
            conf_threshold=conf_thresh,
            imgsz=imgsz,
            device=pipeline_device,
            save_annotated_video=True
        )

        try:
            start_proc = time.time()
            with st.spinner("Processing video frames and tracking individuals..."):
                res = pipeline.process_video(selected_video_path, progress_callback=on_progress)

            if res.status in ["COMPLETED", "PARTIALLY_RECOVERED"]:
                st.session_state[state_key] = res
                st.session_state["latest_active_key"] = state_key
                st.success(f"Processing complete in {round(time.time() - start_proc, 1)}s.")
            else:
                st.error(f"Processing failed: {res.error_message}")
        except Exception as e:
            st.error(f"Execution error: {str(e)}")

    # =========================================================================
    # SECTION 4: RESULTS DISPLAY
    # =========================================================================
    active_res = None
    if state_key and state_key in st.session_state:
        active_res = st.session_state[state_key]
    elif "latest_active_key" in st.session_state and st.session_state["latest_active_key"] in st.session_state:
        active_res = st.session_state[st.session_state["latest_active_key"]]

    if active_res is not None:
        _render_results_section(active_res)
    else:
        _render_saved_runs_browser(results_mgr)

    # =========================================================================
    # SECTION 5: DIAGNOSTICS (COLLAPSIBLE EXPANDER)
    # =========================================================================
    st.markdown('<div class="section-header">5. System & Hardware Diagnostics</div>', unsafe_allow_html=True)
    with st.expander("Detailed System, Device & Tracking Diagnostics", expanded=False):
        _render_diagnostics_section(device_info, active_res)

    # =========================================================================
    # SECTION 6: PLANNED GEOGRAPHIC INTEGRATION (COLLAPSIBLE EXPANDER)
    # =========================================================================
    st.markdown('<div class="section-header">6. Planned Geographic Integration (Phase 2)</div>', unsafe_allow_html=True)
    with st.expander("Geographic Location & Telemetry Architecture (Planned Phase 2)", expanded=False):
        _render_planned_geographic_section()


def _render_results_section(res):
    """Renders the comprehensive results view for an executed video run."""
    st.markdown('<div class="section-header">4. Results & Analytical Findings</div>', unsafe_allow_html=True)

    cs = res.counting_summary
    artifacts = res.saved_artifacts

    # 1. Primary Deliverable: Most Prominent KPI Card
    details = (
        f"Raw IDs: {cs.raw_track_count} | Confirmed Tracks: {cs.confirmed_track_count} | "
        f"Consolidated Clusters: {cs.consolidated_cluster_count} (Fragmentation ratio: {cs.fragmentation_ratio:.1f}x)"
    )
    render_primary_kpi(
        value=cs.estimated_total_unique_people,
        video_name=res.video_name,
        reliability=cs.reliability_level,
        details=details
    )

    # 2. Supporting Secondary Metric Cards
    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    render_supporting_kpi(s_col1, "Peak Observed People", f"{cs.peak_instantaneous_count} people", f"Lower Bound (t={round(cs.peak_timestamp_seconds, 1)}s)")
    render_supporting_kpi(s_col2, "Average Observed People", f"{cs.average_instantaneous_count:.1f} people", "Mean per sampled frame")
    render_supporting_kpi(s_col3, "Raw Tracker IDs", f"{cs.raw_track_count} IDs", f"{cs.consolidated_cluster_count} merged clusters")
    render_supporting_kpi(s_col4, "Processing Duration", f"{round(res.processing_time_seconds, 1)}s", f"Status: {res.status}")

    # Estimation Diagnostic Note
    if cs.derivation_notes:
        st.info(f"**Unique-Person Estimation Note:** {cs.derivation_notes}")

    # 3. Annotated Video Player & Count-over-time Graph
    v_col, c_col = st.columns([1, 1])

    with v_col:
        st.markdown("##### Annotated Video Playback")
        if artifacts and artifacts.annotated_video and Path(artifacts.annotated_video).exists():
            v_path = Path(artifacts.annotated_video)
            v_size_mb = round(v_path.stat().st_size / (1024 * 1024), 2)
            try:
                with open(v_path, "rb") as video_file:
                    video_bytes = video_file.read()
                st.video(video_bytes, format="video/mp4")
                st.caption(f"H.264 Web-Compatible Video: `{v_path.name}` ({v_size_mb} MB) with bounding boxes and drone drift HUD.")
            except Exception as e:
                st.warning(f"Failed to read video file into memory ({e}). Attempting direct path playback:")
                st.video(str(v_path))
        else:
            st.info("Annotated MP4 rendering was disabled or could not be generated.")

    with c_col:
        st.markdown("##### Crowd Density Over Time")
        if cs.frame_observations:
            obs_df = pd.DataFrame([obs.to_dict() for obs in cs.frame_observations])
            if "timestamp_seconds" in obs_df.columns and "instantaneous_count" in obs_df.columns:
                chart_data = obs_df.set_index("timestamp_seconds")[["instantaneous_count"]]
                st.line_chart(chart_data)
        else:
            st.info("No frame observations recorded.")

    # 4. Compact Tracking & Identity Summary
    st.markdown('<div class="section-header">Tracking & Identity Consolidation Summary</div>', unsafe_allow_html=True)
    
    sum_c1, sum_c2, sum_c3 = st.columns(3)
    sum_c1.metric("Raw Tracker IDs Assigned", f"{cs.raw_track_count}")
    sum_c2.metric("Confirmed Physical Identities", f"{cs.consolidated_cluster_count}")
    sum_c3.metric("Fragmentation Consolidation Ratio", f"{cs.fragmentation_ratio:.1f}x")

    tab_tracks, tab_frames = st.tabs([
        "Consolidated Track Records",
        "Per-Frame Instantaneous Counts"
    ])

    with tab_tracks:
        if cs.track_records:
            track_rows = [t.to_dict() for t in cs.track_records if t.track_id > 0]
            st.dataframe(pd.DataFrame(track_rows), use_container_width=True)
        else:
            st.caption("No persistent tracks recorded.")

    with tab_frames:
        if cs.frame_observations:
            st.dataframe(pd.DataFrame([obs.to_dict() for obs in cs.frame_observations]), use_container_width=True)

    # 5. Downloadable Deliverables
    st.markdown('<div class="section-header">Download Deliverables</div>', unsafe_allow_html=True)
    d_col1, d_col2, d_col3, d_col4 = st.columns(4)

    if artifacts and artifacts.counts_csv and Path(artifacts.counts_csv).exists():
        with d_col1:
            with open(artifacts.counts_csv, "rb") as f:
                st.download_button("Download Counts CSV", f.read(), Path(artifacts.counts_csv).name, "text/csv")

    if artifacts and artifacts.tracks_csv and Path(artifacts.tracks_csv).exists():
        with d_col2:
            with open(artifacts.tracks_csv, "rb") as f:
                st.download_button("Download Tracks CSV", f.read(), Path(artifacts.tracks_csv).name, "text/csv")

    if artifacts and artifacts.report_json and Path(artifacts.report_json).exists():
        with d_col3:
            with open(artifacts.report_json, "rb") as f:
                st.download_button("Download Report JSON", f.read(), Path(artifacts.report_json).name, "application/json")

    if artifacts and artifacts.annotated_video and Path(artifacts.annotated_video).exists():
        with d_col4:
            with open(artifacts.annotated_video, "rb") as f:
                st.download_button("Download Annotated MP4", f.read(), Path(artifacts.annotated_video).name, "video/mp4")


def _render_diagnostics_section(device_info, active_res):
    """Renders detailed technical diagnostics in a collapsible section."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Python & PyTorch Environment**")
        st.text(f"Python Executable: {device_info.python_executable}")
        expected_interpreter = r"C:\Users\Charan\SEM_FILES\torch\Scripts\python.exe"
        if device_info.is_expected_interpreter:
            st.caption(f"Verified expected interpreter: `{expected_interpreter}`")
        else:
            st.caption(f"Running on: `{device_info.python_executable}` (Expected: `{expected_interpreter}`)")

        st.text(f"PyTorch Version: {device_info.torch_version}")
        st.text(f"PyTorch CUDA Build: {device_info.cuda_build_version or 'None (CPU-only build)'}")
        st.text(f"CUDA Available (torch.cuda.is_available()): {device_info.is_cuda_available}")

    with col2:
        st.markdown("**GPU Hardware & Model Residence**")
        st.text(f"GPU Device Name: {device_info.device_name}")
        st.text(f"Total VRAM: {f'{device_info.total_vram_gb} GB' if device_info.total_vram_gb else 'N/A'}")
        
        # Real-time VRAM allocation
        mem_stats = DeviceManager.get_memory_stats()
        if mem_stats.get("is_cuda"):
            st.text(f"VRAM Allocated: {mem_stats.get('allocated_mb', 0)} MB")
            st.text(f"VRAM Reserved: {mem_stats.get('reserved_mb', 0)} MB")
            st.text(f"Peak VRAM: {mem_stats.get('max_allocated_mb', 0)} MB")
        else:
            st.text("VRAM Stats: CUDA unavailable (CPU Mode)")

        if active_res and hasattr(active_res, "model_device_verified"):
            st.text(f"Model Parameter Device: {active_res.model_device_verified}")

    if not device_info.is_cuda_available and device_info.recommended_fix:
        st.error(
            f"**Action Required to Enable GPU Acceleration:**\n\n"
            f"Run the following command in Windows PowerShell to reinstall PyTorch with CUDA 12.1 support:\n\n"
            f"```powershell\n{device_info.recommended_fix}\n```"
        )


def _render_planned_geographic_section():
    """Renders the small planned Phase 2 Geographic Telemetry Architecture description."""
    st.info(
        "**Geographic Integration Status: ARCHITECTURE PREPARED (Awaiting Flight Logs / Telemetry Stream).**\n\n"
        "The primary person counting and tracking pipeline operates independently of GPS data. "
        "The underlying architecture is equipped to ingest coordinate streams as soon as the employer "
        "specifies the flight log format or supplies DJI `.SRT` telemetry files."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Ground Subject Projection Principles**
            * *Drone GPS:* Records only aircraft position in the sky (e.g. altitude 80m).
            * *Ground Coordinates:* Requires drone latitude/longitude/altitude AGL, 3-axis gimbal angles, camera FOV, and DEM ray-casting.
            """
        )
    with col2:
        st.markdown(
            """
            **Planned Multi-Source Ingestion**
            * Embedded Video Metadata (ISO 6709)
            * DJI Subtitle Streams (.SRT)
            * External Flight Logs (CSV / KML)
            """
        )


def _render_saved_runs_browser(results_mgr: ResultsManager):
    """Displays existing or past runs if available."""
    runs = results_mgr.list_all_runs()
    if not runs:
        render_empty_state(
            title="No Video Processed Yet",
            description="Select an existing video from the repository or upload a new file above to inspect its metadata and begin counting.",
            action_hint="Select a video to view stream diagnostics and run counting"
        )
        return

    st.markdown('<div class="section-header">Previous Processing Runs</div>', unsafe_allow_html=True)
    run_dict = {f"{r.video_name} ({r.created_at[:16] if r.created_at else r.run_id})": r for r in runs}
    chosen_run_label = st.selectbox("View Saved Run Deliverables:", list(run_dict.keys()))
    run = run_dict[chosen_run_label]

    if run.report_json and run.report_json.exists():
        try:
            with open(run.report_json, "r", encoding="utf-8") as f:
                rdata = json.load(f)
            cs_data = rdata.get("counting_summary", {})
            render_primary_kpi(
                value=cs_data.get("estimated_total_unique_people", 0),
                video_name=run.video_name,
                reliability=cs_data.get("reliability_level", "HISTORICAL RUN"),
                details=f"Raw IDs: {cs_data.get('raw_track_count', 0)}"
            )
            col1, col2, col3 = st.columns(3)
            render_supporting_kpi(col1, "Peak Observed People", f"{cs_data.get('peak_instantaneous_count', 0)} people")
            render_supporting_kpi(col2, "Average Observed People", f"{cs_data.get('average_instantaneous_count', 0.0):.1f} people")
            render_supporting_kpi(col3, "Sampled Frames", cs_data.get("total_sampled_frames", 0))
        except Exception:
            pass

    if run.annotated_video and Path(run.annotated_video).exists():
        st.video(str(run.annotated_video))
