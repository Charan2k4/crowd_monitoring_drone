"""
Streamlit Dashboard Package.
Contains simplified views for People Counting and Future Geographic Architecture.
"""

from src.dashboard.counting_view import render_counting_view
from src.dashboard.geographic_view import render_geographic_view

__all__ = ["render_counting_view", "render_geographic_view"]
