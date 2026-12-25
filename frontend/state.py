"""
Session state management and navigation page specifications for the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import streamlit as st


@dataclass(frozen=True)
class PageSpec:
    """Metadata describing a single dashboard navigation section."""

    key: str
    title: str
    icon: str
    description: str

    @property
    def label(self) -> str:
        """Return display label with icon for sidebar navigation."""
        return f"{self.icon}  {self.title}"


PAGE_SPECS: tuple[PageSpec, ...] = (
    PageSpec(
        key="home",
        title="Home Dashboard",
        icon="🏠",
        description="Project overview, pipeline status summary, and workspace navigation.",
    ),
    PageSpec(
        key="upload",
        title="Dataset Upload",
        icon="📁",
        description="Upload CSV datasets, load samples, select columns, and validate data.",
    ),
    PageSpec(
        key="preprocessing",
        title="Data Preprocessing",
        icon="🧹",
        description="Configure missing value handling, resampling, and data splitting.",
    ),
    PageSpec(
        key="eda",
        title="Exploratory Data Analysis",
        icon="📊",
        description="Inspect trend, seasonality, distribution, and stationarity charts.",
    ),
    PageSpec(
        key="features",
        title="Feature Engineering",
        icon="⚙️",
        description="Define lag features, rolling statistics, and calendar variables.",
    ),
    PageSpec(
        key="training",
        title="Model Training",
        icon="🤖",
        description="Select forecasting models and configure training parameters.",
    ),
    PageSpec(
        key="comparison",
        title="Model Comparison",
        icon="⚖️",
        description="Compare trained models across standard forecasting error metrics.",
    ),
    PageSpec(
        key="forecasting",
        title="Future Forecasting",
        icon="🔮",
        description="Configure horizon settings and inspect future forecast outputs.",
    ),
    PageSpec(
        key="reports",
        title="Reports",
        icon="📑",
        description="Review generated artifacts and prepare summary exports.",
    ),
)

PAGE_BY_TITLE: Dict[str, PageSpec] = {spec.title: spec for spec in PAGE_SPECS}

SUPPORTED_DATASET_EXTENSIONS: tuple[str, ...] = (".csv",)


def count_local_datasets(base_dir: Path) -> int:
    """Count supported CSV dataset files currently stored in the datasets directory."""
    datasets_dir = base_dir / "datasets"
    if not datasets_dir.is_dir():
        return 0
    return sum(
        1
        for item in datasets_dir.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_DATASET_EXTENSIONS
    )


def default_preprocessing_settings() -> Dict[str, Any]:
    """Return default persistent preprocessing UI settings."""
    return {
        "train_split": 80,
        "duplicate_strategy": "Aggregate Duplicates (Mean for Numeric Columns)",
        "missing_strategy": "Linear Interpolation (Time-Series, Split-Safe)",
        "outlier_method": "IQR (Interquartile Range)",
        "iqr_threshold": 1.5,
        "z_threshold": 3.0,
        "outlier_strategy": "Flag Only (Keep Original Values)",
    }


def default_eda_settings() -> Dict[str, Any]:
    """Return default persistent EDA UI settings."""
    return {
        "time_preset": "Full Range",
        "rolling_window": 7,
        "max_lags": 24,
        "show_trend_line": True,
        "custom_date_range": None,
    }


def default_feature_settings() -> Dict[str, Any]:
    """Return default persistent feature engineering UI settings."""
    return {
        "lags": [1, 2, 3, 7],
        "rolling_windows": [3, 7],
        "rolling_stats": ["Mean", "Std", "Min", "Max"],
        "date_features": ["Year", "Month", "Day", "Day of week", "Quarter"],
        "extra_numeric": None,  # None means initialize from dataset predictors
        "lag_extra_numeric": True,
        "missing_row_strategy": "Drop Initial Warm-up Rows (Recommended for ML)",
        "scaler_name": "None (Raw Features)",
    }


def init_dashboard_state(base_dir: Path) -> None:
    """Initialize required Streamlit session state keys without overwriting user selections."""
    local_count = count_local_datasets(base_dir)
    defaults: dict[str, object] = {
        "active_page": PAGE_SPECS[0].title,
        "total_datasets": local_count,
        "selected_model": "None Selected",
        "forecasting_status": "Not Started",
        "last_prediction_status": "No Runs Yet",
        # Dataset state
        "active_dataset_df": None,
        "active_dataset_meta": None,
        "active_dataset_source_id": None,
        "selected_date_col": None,
        "selected_target_col": None,
        "dataset_validation_report": None,
        "dataset_load_error": None,
        # Preprocessing state & persistent settings
        "preprocessed_df": None,
        "preprocessed_train_df": None,
        "preprocessed_test_df": None,
        "preprocessing_result": None,
        "preprocessing_error": None,
        "preprocessing_settings": default_preprocessing_settings(),
        # EDA state & persistent settings
        "eda_settings": default_eda_settings(),
        "eda_report_cache": None,
        # Feature engineering state & persistent settings
        "feature_engineering_result": None,
        "feature_engineering_error": None,
        "feature_engineering_settings": default_feature_settings(),
        "X_train": None,
        "y_train": None,
        "X_test": None,
        "y_test": None,
        # Model training & evaluation state
        "trained_models": {},
        "trained_model_signatures": {},
        "training_errors": {},
        "prepared_training_data": None,
        "saved_prediction_preview": None,
        "training_settings": {
            "select_all": True,
            "selected_labels": None,
            "train_split_fallback": 80,
            "random_seed": 42,
            "save_models": True,
        },
        "model_comparison_report": None,
        "comparison_signature": None,
        "comparison_error": None,
        "comparison_settings": {
            "metric": "RMSE",
            "train_pct": 70,
            "val_pct": 15,
            "selected_labels": None,
            "rnn_epochs": 20,
            "random_seed": 42,
        },
        # Future forecasting state
        "future_forecast_result": None,
        "future_forecast_error": None,
        "forecast_settings": {
            "freq_choice": "Auto-Detected",
            "horizon_mode": "Preset Steps",
            "include_intervals": True,
        },
        # Reports state
        "last_report_artifact": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    active_meta = st.session_state.get("active_dataset_meta")
    extra_uploaded = (
        1 if active_meta and active_meta.get("source_type") == "upload" else 0
    )
    st.session_state["total_datasets"] = local_count + extra_uploaded
