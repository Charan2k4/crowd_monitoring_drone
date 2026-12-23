"""
Professional Enterprise UI Components and Styling for Drone Analytics Dashboard.

Provides:
- Clean, high-contrast dark theme (slate/navy with precision blue accents).
- High-visibility primary KPI card for Estimated Total Unique People.
- Secondary supporting metric cards (Peak count, Average count, Frames processed).
- Crisp status badges and instructional empty states.
- Zero decorative clutter, balanced spacing, and refined typography.
"""

import streamlit as st


def apply_custom_css():
    """Injects high-end, clean enterprise styling into the Streamlit dashboard."""
    st.markdown(
        """
        <style>
        /* Base Application Canvas */
        .stApp {
            background-color: #0b0f19;
            color: #f1f5f9;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }

        /* Top Header Styling */
        .app-header {
            background-color: #131b2e;
            border: 1px solid rgba(148, 163, 184, 0.15);
            padding: 18px 24px;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        .app-title {
            font-size: 22px;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.3px;
            margin: 0;
        }

        .app-subtitle {
            color: #94a3b8;
            font-size: 13px;
            margin-top: 4px;
            font-weight: 400;
        }

        /* Primary Deliverable KPI Card */
        .kpi-primary-container {
            background-color: #131f37;
            border: 1px solid #0284c7;
            border-left: 5px solid #38bdf8;
            border-radius: 8px;
            padding: 20px 24px;
            margin: 16px 0 20px 0;
        }

        .kpi-primary-label {
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #38bdf8;
            margin-bottom: 6px;
        }

        .kpi-primary-number {
            font-size: 38px;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.1;
        }

        .kpi-primary-desc {
            font-size: 12px;
            color: #94a3b8;
            margin-top: 6px;
        }

        /* Supporting Secondary Metric Cards */
        .kpi-secondary-card {
            background-color: #131b2e;
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 8px;
            padding: 14px 18px;
            text-align: left;
            height: 100%;
        }

        .kpi-secondary-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #94a3b8;
            margin-bottom: 4px;
        }

        .kpi-secondary-number {
            font-size: 24px;
            font-weight: 700;
            color: #f8fafc;
        }

        .kpi-secondary-subtext {
            font-size: 11px;
            color: #64748b;
            margin-top: 3px;
        }

        /* Status Badges */
        .status-pill {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.3px;
        }

        .status-valid {
            background-color: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.3);
        }

        .status-partial {
            background-color: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(251, 191, 36, 0.3);
        }

        .status-error {
            background-color: rgba(239, 68, 68, 0.15);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.3);
        }

        /* Empty State */
        .empty-state-card {
            background-color: #131b2e;
            border: 1px dashed rgba(148, 163, 184, 0.25);
            border-radius: 8px;
            padding: 32px 24px;
            text-align: center;
            color: #94a3b8;
            margin: 16px 0;
        }

        .empty-state-title {
            color: #e2e8f0;
            font-size: 15px;
            font-weight: 600;
            margin-bottom: 6px;
        }

        .empty-state-text {
            font-size: 13px;
            max-width: 480px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* Section Dividers */
        .section-header {
            font-size: 15px;
            font-weight: 600;
            color: #e2e8f0;
            margin: 20px 0 10px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_header(title: str, subtitle: str):
    """Renders the top application header."""
    st.markdown(
        f"""
        <div class="app-header">
            <h1 class="app-title">{title}</h1>
            <div class="app-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_primary_kpi(value: int, video_name: str, reliability: str = "HIGH", details: str = ""):
    """
    Renders the most prominent primary metric card:
    ESTIMATED TOTAL UNIQUE PEOPLE ACROSS THE ENTIRE VIDEO
    """
    detail_html = f" &bull; {details}" if details else ""
    st.markdown(
        f"""
        <div class="kpi-primary-container">
            <div class="kpi-primary-label">ESTIMATED TOTAL UNIQUE PEOPLE ACROSS THE ENTIRE VIDEO</div>
            <div class="kpi-primary-number">{value:,} <span style="font-size: 20px; font-weight: 500; color: #94a3b8;">unique individuals</span></div>
            <div class="kpi-primary-desc">
                Source: <b>{video_name}</b> &bull; Reliability Status: <b>{reliability}</b>{detail_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_supporting_kpi(col, label: str, value: str | int | float, subtext: str = ""):
    """Renders a secondary metric inside a Streamlit column."""
    with col:
        st.markdown(
            f"""
            <div class="kpi-secondary-card">
                <div class="kpi-secondary-label">{label}</div>
                <div class="kpi-secondary-number">{value}</div>
                <div class="kpi-secondary-subtext">{subtext}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


def render_empty_state(title: str, description: str, action_hint: str = ""):
    """Renders a clean, professional empty state container."""
    hint_html = f'<div style="font-size: 12px; color: #38bdf8; font-weight: 500; margin-top: 10px;">{action_hint}</div>' if action_hint else ""
    st.markdown(
        f"""
        <div class="empty-state-card">
            <div class="empty-state-title">{title}</div>
            <div class="empty-state-text">{description}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True
    )
