"""
Main Streamlit Application Entrypoint — Drone Analytics System.

Coordinates application navigation, hardware device diagnostics, and modular workspace views.
"""

import sys
from pathlib import Path
import streamlit as st
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL_PATH
from src.device_manager import DeviceManager
from src.dashboard.components import apply_custom_css
from src.dashboard.counting_view import render_counting_view


def main():
    st.set_page_config(
        page_title="Drone Analytics — Human Counting & Crowd Monitoring",
        page_icon="🔭",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Apply professional enterprise styling
    apply_custom_css()

    # Query live hardware diagnostics
    device_info = DeviceManager.get_device_info()

    # --- SIDEBAR: COMPACT SYSTEM STATUS ---
    st.sidebar.markdown(
        """
        <div style="padding: 6px 0 14px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.15); margin-bottom: 14px;">
            <div style="font-size: 17px; font-weight: 700; color: #ffffff; letter-spacing: -0.2px;">Drone Analytics</div>
            <div style="font-size: 12px; color: #94a3b8; font-weight: 400; margin-top: 2px;">Human Counting & Crowd Monitoring</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Compact Inference Device Status Card
    if device_info.is_cuda_available:
        st.sidebar.markdown(
            f"""
            <div style="background-color: #131b2e; border: 1px solid rgba(52, 211, 153, 0.3); border-radius: 6px; padding: 10px 12px; margin-bottom: 10px;">
                <div style="font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #34d399;">Inference Device</div>
                <div style="font-size: 13px; font-weight: 600; color: #f8fafc; margin-top: 2px;">GPU &bull; {device_info.device_name}</div>
                <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">{device_info.total_vram_gb} GB VRAM &bull; CUDA {device_info.cuda_build_version}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.sidebar.markdown(
            f"""
            <div style="background-color: #131b2e; border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 6px; padding: 10px 12px; margin-bottom: 10px;">
                <div style="font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #fbbf24;">Inference Device</div>
                <div style="font-size: 13px; font-weight: 600; color: #f8fafc; margin-top: 2px;">CPU Mode (Fallback)</div>
                <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">PyTorch CPU-only build</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Compact Detection Model Status Card
    if DEFAULT_MODEL_PATH.exists():
        model_size_mb = round(DEFAULT_MODEL_PATH.stat().st_size / (1024 * 1024), 1)
        st.sidebar.markdown(
            f"""
            <div style="background-color: #131b2e; border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 6px; padding: 10px 12px; margin-bottom: 14px;">
                <div style="font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #38bdf8;">Detection Model</div>
                <div style="font-size: 13px; font-weight: 600; color: #f8fafc; margin-top: 2px;">{DEFAULT_MODEL_PATH.name}</div>
                <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">YOLO11 Weights ({model_size_mb} MB)</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.sidebar.markdown(
            f"""
            <div style="background-color: #131b2e; border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 6px; padding: 10px 12px; margin-bottom: 14px;">
                <div style="font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: #f87171;">Detection Model</div>
                <div style="font-size: 13px; font-weight: 600; color: #f8fafc; margin-top: 2px;">Weights Missing</div>
                <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">Ensure {DEFAULT_MODEL_PATH.name} is in root</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Main dashboard view
    render_counting_view()


if __name__ == "__main__":
    main()
