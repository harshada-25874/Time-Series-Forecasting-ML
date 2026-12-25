"""Page registry mapping navigation titles to section view renderers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from frontend.pages.data_pages import (
    render_data_preprocessing,
    render_dataset_upload,
    render_exploratory_data_analysis,
    render_feature_engineering,
)
from frontend.pages.home import render_home_dashboard
from frontend.pages.modeling_pages import (
    render_future_forecasting,
    render_model_comparison,
    render_model_training,
    render_reports,
)


def render_active_page(
    page_title: str,
    base_dir: Path,
    dir_status: Dict[str, bool],
) -> None:
    """Dispatch rendering to the selected dashboard section."""
    if page_title == "Home Dashboard":
        render_home_dashboard(base_dir=base_dir, dir_status=dir_status)
    elif page_title == "Dataset Upload":
        render_dataset_upload(base_dir=base_dir)
    elif page_title == "Data Preprocessing":
        render_data_preprocessing()
    elif page_title == "Exploratory Data Analysis":
        render_exploratory_data_analysis()
    elif page_title == "Feature Engineering":
        render_feature_engineering()
    elif page_title == "Model Training":
        render_model_training(base_dir=base_dir)
    elif page_title == "Model Comparison":
        render_model_comparison(base_dir=base_dir)
    elif page_title == "Future Forecasting":
        render_future_forecasting(base_dir=base_dir)
    elif page_title == "Reports":
        render_reports(base_dir=base_dir)
    else:
        render_home_dashboard(base_dir=base_dir, dir_status=dir_status)
