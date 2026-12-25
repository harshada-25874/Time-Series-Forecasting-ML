"""Frontend package for the Time Series Forecasting Streamlit dashboard."""

from frontend.state import PAGE_SPECS, PageSpec, init_dashboard_state
from frontend.styles import inject_custom_css

__all__ = [
    "PAGE_SPECS",
    "PageSpec",
    "init_dashboard_state",
    "inject_custom_css",
]
