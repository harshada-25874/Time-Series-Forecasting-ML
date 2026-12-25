"""
Main Streamlit application entry point for Time Series Forecasting Using Machine Learning.

Phase 2: Frontend Dashboard with modular UI components, navigation, and placeholders.
"""

from __future__ import annotations

import logging
from importlib import metadata
from pathlib import Path
from typing import Dict

import streamlit as st

from frontend.components import (
    render_app_header,
    render_sidebar_navigation,
    render_summary_cards,
)
from frontend.pages import render_active_page
from frontend.state import PAGE_SPECS, init_dashboard_state
from frontend.styles import inject_custom_css

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("time_series_forecasting")

REQUIRED_PACKAGES: tuple[str, ...] = (
    "streamlit",
    "pandas",
    "numpy",
    "scikit-learn",
    "statsmodels",
    "xgboost",
    "tensorflow",
    "keras",
    "plotly",
    "matplotlib",
)

PROJECT_DIRECTORIES: tuple[str, ...] = (
    "frontend",
    "backend",
    "models",
    "datasets",
    "results",
    "utils",
)

PROJECT_TITLE = "Time Series Forecasting Using Machine Learning"
PROJECT_DESCRIPTION = (
    "An interactive analytics workspace for uploading time series datasets, "
    "exploring temporal patterns, engineering features, comparing ML and deep learning models, "
    "and generating future forecasts."
)


def configure_page() -> None:
    """Configure Streamlit page title, icon, layout, and sidebar defaults."""
    st.set_page_config(
        page_title=PROJECT_TITLE,
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def get_environment_status() -> Dict[str, str]:
    """Return installed versions (or missing status) for all core stack packages."""
    status: Dict[str, str] = {}
    for package in REQUIRED_PACKAGES:
        try:
            status[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            status[package] = "Not installed"
        except Exception as exc:
            logger.warning("Failed to inspect package %s: %s", package, exc)
            status[package] = "Error"
    return status


def check_project_directories(base_dir: Path) -> Dict[str, bool]:
    """Verify that the expected project subdirectories exist."""
    return {
        folder: (base_dir / folder).is_dir()
        for folder in PROJECT_DIRECTORIES
    }


def main() -> None:
    """Application entry point with top-level error handling."""
    try:
        configure_page()
    except Exception as exc:
        logger.exception("Failed to configure Streamlit page settings.")
        st.error(f"Page configuration error: {exc}")
        return

    try:
        inject_custom_css()
        base_dir = Path(__file__).resolve().parent
        init_dashboard_state(base_dir)

        package_status = get_environment_status()
        dir_status = check_project_directories(base_dir)

        selected_page = render_sidebar_navigation(
            pages=PAGE_SPECS,
            package_status=package_status,
        )

        render_app_header(
            title=PROJECT_TITLE,
            description=PROJECT_DESCRIPTION,
        )
        render_summary_cards()

        render_active_page(
            page_title=selected_page,
            base_dir=base_dir,
            dir_status=dir_status,
        )
    except Exception as exc:
        logger.exception("An unexpected error occurred while rendering the dashboard.")
        st.error(
            "An unexpected error occurred while rendering the dashboard. "
            "Please verify your environment and try again."
        )
        with st.expander("Error Details"):
            st.exception(exc)


if __name__ == "__main__":
    main()
