"""
Data-stage dashboard views: Dataset Upload, Data Preprocessing, EDA, and Feature Engineering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.dataset_manager import (
    DatasetLoadResult,
    DatasetValidationReport,
    SampleDatasetInfo,
    build_column_summary_table,
    format_file_size,
    infer_candidate_columns,
    list_sample_datasets,
    load_csv_dataset,
    validate_dataset,
)
from backend.eda import EDAReport, run_eda_analysis
from backend.feature_engineering import (
    DATE_FEATURE_OPTIONS,
    DEFAULT_LAG_OPTIONS,
    DEFAULT_ROLLING_WINDOWS,
    MISSING_ROW_STRATEGIES as FE_MISSING_ROW_STRATEGIES,
    ROLLING_STAT_OPTIONS,
    SCALER_OPTIONS,
    FeatureEngineeringConfig,
    FeatureEngineeringResult,
    generate_features,
    get_available_numeric_predictors,
)
from backend.preprocessing import (
    DUPLICATE_STRATEGIES,
    MISSING_VALUE_STRATEGIES,
    OUTLIER_DETECTION_METHODS,
    OUTLIER_HANDLING_STRATEGIES,
    PreprocessingConfig,
    PreprocessingResult,
    run_preprocessing_pipeline,
)
from frontend.components import (
    render_empty_state,
    render_page_header,
    render_plotly_placeholder,
)
from frontend.eda_charts import (
    build_autocorrelation_chart,
    build_correlation_heatmap,
    build_decomposition_chart,
    build_distribution_histogram,
    build_historical_line_chart,
    build_matplotlib_diagnostic_figure,
    build_outlier_boxplot,
    build_rolling_stats_chart,
    build_seasonal_profile_chart,
)
from frontend.styles import PALETTE


def _clear_downstream_preprocessing_and_features() -> None:
    """Clear preprocessed and engineered feature state without mutating raw dataset."""
    for key in (
        "preprocessed_df",
        "preprocessed_train_df",
        "preprocessed_test_df",
        "preprocessing_result",
        "preprocessing_error",
        "feature_engineering_result",
        "feature_engineering_error",
        "X_train",
        "y_train",
        "X_test",
        "y_test",
        "prepared_training_data",
        "saved_prediction_preview",
        "model_comparison_report",
        "comparison_signature",
        "comparison_error",
        "future_forecast_result",
        "future_forecast_error",
        "eda_report_cache",
        "last_report_artifact",
    ):
        st.session_state[key] = None
    st.session_state["trained_models"] = {}
    st.session_state["trained_model_signatures"] = {}
    st.session_state["training_errors"] = {}


def _clear_feature_engineering_state() -> None:
    """Clear only engineered feature outputs when preprocessing changes."""
    for key in (
        "feature_engineering_result",
        "feature_engineering_error",
        "X_train",
        "y_train",
        "X_test",
        "y_test",
        "prepared_training_data",
        "saved_prediction_preview",
        "model_comparison_report",
        "comparison_signature",
        "comparison_error",
        "future_forecast_result",
        "future_forecast_error",
        "eda_report_cache",
        "last_report_artifact",
    ):
        st.session_state[key] = None
    st.session_state["trained_models"] = {}
    st.session_state["trained_model_signatures"] = {}
    st.session_state["training_errors"] = {}


def _store_loaded_dataset(
    result: DatasetLoadResult,
    source_type: str,
    source_id: str,
    preferred_date_col: Optional[str] = None,
    preferred_target_col: Optional[str] = None,
) -> None:
    """Persist loaded dataset, inferred column defaults, and validation report in session state."""
    df = result.dataframe
    date_candidates, numeric_candidates = infer_candidate_columns(df)

    default_date = (
        preferred_date_col
        if preferred_date_col in df.columns
        else (date_candidates[0] if date_candidates else str(df.columns[0]))
    )

    available_targets = [c for c in numeric_candidates if c != default_date]
    if preferred_target_col in df.columns and preferred_target_col != default_date:
        default_target = preferred_target_col
    elif available_targets:
        default_target = available_targets[0]
    else:
        fallback_cols = [str(c) for c in df.columns if str(c) != default_date]
        default_target = fallback_cols[0] if fallback_cols else str(df.columns[0])

    report = validate_dataset(df, date_column=default_date, target_column=default_target)

    st.session_state["active_dataset_df"] = df
    st.session_state["active_dataset_meta"] = {
        "filename": result.filename,
        "size_bytes": result.size_bytes,
        "size_formatted": format_file_size(result.size_bytes),
        "memory_usage_bytes": result.memory_usage_bytes,
        "memory_formatted": format_file_size(result.memory_usage_bytes),
        "row_count": result.row_count,
        "column_count": result.column_count,
        "column_names": result.column_names,
        "dtypes": result.dtypes,
        "source_type": source_type,
    }
    st.session_state["active_dataset_source_id"] = source_id
    st.session_state["selected_date_col"] = default_date
    st.session_state["selected_target_col"] = default_target
    st.session_state.pop("dataset_date_col_select", None)
    st.session_state.pop("dataset_target_col_select", None)
    st.session_state["dataset_validation_report"] = report
    st.session_state["dataset_load_error"] = None
    if "feature_engineering_settings" in st.session_state:
        st.session_state["feature_engineering_settings"]["extra_numeric"] = None
    _clear_downstream_preprocessing_and_features()
    if not report.is_valid:
        st.session_state["forecasting_status"] = "Validation Failed"
    elif st.session_state.get("selected_model", "None Selected") == "None Selected":
        st.session_state["forecasting_status"] = "Dataset Validated"


def _clear_active_dataset() -> None:
    """Reset active dataset state and related validation metadata."""
    st.session_state["active_dataset_df"] = None
    st.session_state["active_dataset_meta"] = None
    st.session_state["active_dataset_source_id"] = None
    st.session_state["selected_date_col"] = None
    st.session_state["selected_target_col"] = None
    st.session_state.pop("dataset_date_col_select", None)
    st.session_state.pop("dataset_target_col_select", None)
    st.session_state["dataset_validation_report"] = None
    st.session_state["dataset_load_error"] = None
    _clear_downstream_preprocessing_and_features()
    if st.session_state.get("selected_model", "None Selected") == "None Selected":
        st.session_state["forecasting_status"] = "Not Started"


def render_active_dataset_banner() -> None:
    """Display a concise banner showing the currently active dataset across pages."""
    meta = st.session_state.get("active_dataset_meta")
    date_col = st.session_state.get("selected_date_col")
    target_col = st.session_state.get("selected_target_col")
    report: Optional[DatasetValidationReport] = st.session_state.get(
        "dataset_validation_report"
    )
    if not meta:
        return

    status_label = "Validated" if (report and report.is_valid) else "Needs Validation"
    st.info(
        f"**Active Dataset:** `{meta['filename']}` "
        f"({meta['row_count']:,} rows × {meta['column_count']} columns) | "
        f"**Date Column:** `{date_col}` | **Target Column:** `{target_col}` | "
        f"**Status:** {status_label}"
    )


def _render_dataset_metadata_and_preview(
    df: pd.DataFrame,
    meta: Dict[str, object],
) -> None:
    """Display dataset metadata summary, column details, and interactive preview table."""
    st.subheader("Dataset Overview & Metadata")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Filename", str(meta["filename"]))
    m2.metric("Rows", f"{int(meta['row_count']):,}")
    m3.metric("Columns", f"{int(meta['column_count'])}")
    m4.metric("Dataset Size", str(meta["size_formatted"]))

    st.caption(
        f"Column Names: {', '.join(meta['column_names'])}  •  "
        f"In-Memory Size: {meta['memory_formatted']}"
    )

    tab_preview, tab_schema = st.tabs(
        ["📋 Interactive Data Preview", "🧬 Column Names & Data Types"]
    )
    with tab_preview:
        st.dataframe(df, width="stretch", height=340)
    with tab_schema:
        schema_df = build_column_summary_table(df)
        st.dataframe(schema_df, width="stretch", hide_index=True)


def _render_column_selection_and_validation(df: pd.DataFrame) -> None:
    """Render date/target column selectors and live validation feedback."""
    st.subheader("Column Selection & Validation")
    columns = [str(col) for col in df.columns]

    current_date = st.session_state.get("selected_date_col")
    if current_date not in columns:
        current_date = columns[0]

    current_target = st.session_state.get("selected_target_col")
    if current_target not in columns:
        current_target = columns[1] if len(columns) > 1 else columns[0]

    sel_col1, sel_col2, sel_col3 = st.columns([2, 2, 1])
    with sel_col1:
        selected_date = st.selectbox(
            "Date / Time Column",
            options=columns,
            index=columns.index(current_date),
            key="dataset_date_col_select",
            help="Select the column containing dates or timestamps.",
        )
    with sel_col2:
        selected_target = st.selectbox(
            "Target Column to Forecast",
            options=columns,
            index=columns.index(current_target),
            key="dataset_target_col_select",
            help="Select the numeric column you want to forecast.",
        )
    with sel_col3:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        validate_clicked = st.button(
            "Validate Dataset",
            width="stretch",
            key="validate_dataset_btn",
        )

    selection_changed = (
        selected_date != st.session_state.get("selected_date_col")
        or selected_target != st.session_state.get("selected_target_col")
    )

    if (
        selection_changed
        or validate_clicked
        or st.session_state.get("dataset_validation_report") is None
    ):
        report = validate_dataset(
            df,
            date_column=selected_date,
            target_column=selected_target,
        )
        st.session_state["selected_date_col"] = selected_date
        st.session_state["selected_target_col"] = selected_target
        st.session_state["dataset_validation_report"] = report
        if selection_changed:
            _clear_downstream_preprocessing_and_features()
        if not report.is_valid:
            st.session_state["forecasting_status"] = "Validation Failed"
        elif st.session_state.get("selected_model", "None Selected") == "None Selected":
            st.session_state["forecasting_status"] = "Dataset Validated"
        if selection_changed or validate_clicked:
            st.rerun()

    report: Optional[DatasetValidationReport] = st.session_state.get(
        "dataset_validation_report"
    )
    if report is None:
        return

    if report.is_valid:
        st.success(
            f"Validation passed: `{report.date_column}` contains valid dates and "
            f"`{report.target_column}` contains numeric target values."
        )
    else:
        st.error("Dataset validation failed. Please review the issues below.")

    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        "Date Column Check",
        "Valid" if report.date_valid else "Invalid",
        f"{report.date_parse_success_rate * 100:.1f}% parsed",
    )
    v2.metric(
        "Target Numeric Check",
        "Valid" if report.target_valid else "Invalid",
        f"{report.non_numeric_target_count} non-numeric",
    )
    v3.metric(
        "Missing Values",
        f"{report.missing_values_total:,}",
        f"{len(report.missing_by_column)} column(s)" if report.missing_by_column else "None detected",
    )
    v4.metric(
        "Duplicate Rows",
        f"{report.duplicate_rows_count:,}",
        f"{report.duplicate_timestamp_count:,} duplicate dates",
    )

    for err in report.errors:
        st.error(err)
    for warn in report.warnings:
        st.warning(warn)

    if report.missing_by_column:
        with st.expander("Missing Values Breakdown by Column", expanded=False):
            missing_df = pd.DataFrame(
                [
                    {"Column": col, "Missing Values": cnt}
                    for col, cnt in report.missing_by_column.items()
                ]
            )
            st.dataframe(missing_df, width="stretch", hide_index=True)


def render_dataset_upload(base_dir: Path) -> None:
    """Render the Dataset Upload section with CSV upload, sample datasets, and validation."""
    render_page_header(
        icon="📁",
        title="Dataset Upload",
        subtitle="Upload any CSV time series file or load a sample dataset to inspect and validate.",
        badge_text="Step 1 • Data Ingestion",
    )

    upload_col, sample_col = st.columns([1, 1])

    with upload_col:
        st.subheader("Upload CSV File")
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload any comma-separated (.csv) time series dataset.",
            key="dataset_file_uploader",
        )
        if uploaded_file is None:
            st.session_state["last_handled_upload_id"] = None
        else:
            upload_id = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            if upload_id != st.session_state.get("last_handled_upload_id"):
                st.session_state["last_handled_upload_id"] = upload_id
                try:
                    with st.spinner(f"Loading '{uploaded_file.name}'..."):
                        result = load_csv_dataset(
                            uploaded_file,
                            filename=uploaded_file.name,
                            file_size_bytes=uploaded_file.size,
                        )
                        _store_loaded_dataset(
                            result=result,
                            source_type="upload",
                            source_id=upload_id,
                        )
                    st.rerun()
                except Exception as exc:
                    st.session_state["dataset_load_error"] = str(exc)

    with sample_col:
        st.subheader("Sample Datasets")
        samples = list_sample_datasets(base_dir / "datasets")
        if samples:
            sample_by_name: Dict[str, SampleDatasetInfo] = {
                s.display_name: s for s in samples
            }
            chosen_sample_name = st.selectbox(
                "Select a sample time series dataset",
                options=list(sample_by_name.keys()),
                key="sample_dataset_selector",
            )
            chosen_sample = sample_by_name[chosen_sample_name]
            st.caption(chosen_sample.description)

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button(
                    "Load Sample Dataset",
                    width="stretch",
                    key="load_sample_dataset_btn",
                ):
                    sample_path = base_dir / "datasets" / chosen_sample.filename
                    try:
                        with st.spinner(f"Loading sample '{chosen_sample.display_name}'..."):
                            result = load_csv_dataset(sample_path)
                            _store_loaded_dataset(
                                result=result,
                                source_type="sample",
                                source_id=f"sample:{chosen_sample.filename}",
                                preferred_date_col=chosen_sample.default_date_col,
                                preferred_target_col=chosen_sample.default_target_col,
                            )
                        st.rerun()
                    except Exception as exc:
                        st.session_state["dataset_load_error"] = str(exc)
            with btn_col2:
                if st.button(
                    "Clear Active Dataset",
                    disabled=st.session_state.get("active_dataset_df") is None,
                    width="stretch",
                    key="clear_active_dataset_btn",
                ):
                    _clear_active_dataset()
                    st.rerun()
        else:
            st.info("No sample datasets found in `datasets/`.")

    load_error = st.session_state.get("dataset_load_error")
    if load_error:
        st.error(f"Could not load dataset: {load_error}")

    st.divider()

    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    active_meta: Optional[Dict[str, object]] = st.session_state.get("active_dataset_meta")

    if active_df is not None and active_meta is not None:
        _render_dataset_metadata_and_preview(active_df, active_meta)
        st.divider()
        _render_column_selection_and_validation(active_df)
    else:
        render_empty_state(
            icon="📄",
            title="No Dataset Loaded",
            message=(
                "Upload a CSV file on the left or load one of the built-in sample datasets "
                "(Daily Sales, Electricity Consumption, or Weather Forecasting) to inspect "
                "its structure and validate date and target columns."
            ),
            next_step="Supported input: CSV file with at least one date/time column and one numeric column",
        )


def _build_preprocessing_chart(result: PreprocessingResult) -> go.Figure:
    """Build an interactive Plotly figure showing before/after series, outliers, and train split."""
    df_after = result.after_df
    date_col = result.date_column
    target_col = result.target_column
    dates = df_after[date_col]

    fig = go.Figure()

    if result.outliers_handled > 0:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=result.pre_outlier_target,
                mode="lines",
                name="Before Outlier Handling",
                line=dict(color="#94A3B8", width=1.6, dash="dot"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_after[target_col],
            mode="lines",
            name="Preprocessed Series",
            line=dict(color=PALETTE["accent"], width=2.2),
        )
    )

    if result.outliers_detected > 0:
        outlier_dates = dates[result.outlier_mask]
        outlier_vals = result.pre_outlier_target[result.outlier_mask]
        fig.add_trace(
            go.Scatter(
                x=outlier_dates,
                y=outlier_vals,
                mode="markers",
                name=f"Detected Outliers ({result.outliers_detected})",
                marker=dict(color="#DC2626", size=8, symbol="circle-open", line=dict(width=2)),
            )
        )

    if result.outlier_upper_bound is not None:
        fig.add_hline(
            y=result.outlier_upper_bound,
            line_dash="dash",
            line_color="#D97706",
            annotation_text="Train Upper Bound",
            annotation_position="top left",
        )
    if result.outlier_lower_bound is not None:
        fig.add_hline(
            y=result.outlier_lower_bound,
            line_dash="dash",
            line_color="#D97706",
            annotation_text="Train Lower Bound",
            annotation_position="bottom left",
        )

    split_iso = result.split_cutoff_timestamp.isoformat()
    fig.add_vline(
        x=split_iso,
        line_dash="dash",
        line_color=PALETTE["success"],
    )
    fig.add_annotation(
        x=split_iso,
        y=1.02,
        yref="paper",
        text="Train | Test Split",
        showarrow=False,
        font=dict(size=11, color=PALETTE["success"]),
        bgcolor="#ECFDF5",
        bordercolor=PALETTE["success"],
        borderwidth=1,
    )

    fig.update_layout(
        title=f"Preprocessed Series & Outlier Detection ({target_col})",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=24, t=56, b=40),
        xaxis_title=date_col,
        yaxis_title=target_col,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
    )
    return fig


def render_data_preprocessing() -> None:
    """Render the Data Preprocessing section with leakage-safe controls, charts, and summary."""
    render_page_header(
        icon="🧹",
        title="Data Preprocessing",
        subtitle="Convert dates, sort chronologically, handle duplicates/missing values/outliers, and inspect regularity.",
        badge_text="Step 2 • Data Cleaning",
    )
    render_active_dataset_banner()

    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")
    val_report: Optional[DatasetValidationReport] = st.session_state.get("dataset_validation_report")

    if active_df is None or not date_col or not target_col:
        render_empty_state(
            icon="🧹",
            title="No Dataset Selected for Preprocessing",
            message="Load and validate a CSV dataset on the Dataset Upload page before running preprocessing.",
            next_step="Go to Dataset Upload to select your CSV, date column, and target column",
        )
        return

    if val_report is not None and not val_report.is_valid:
        st.error(
            "Dataset validation failed on Dataset Upload. Please select a valid date column "
            "and numeric target column before running preprocessing."
        )
        return

    prep_cfg = st.session_state.setdefault("preprocessing_settings", {})

    ctrl_col, viz_col = st.columns([1, 2])
    with ctrl_col:
        st.subheader("Preprocessing Options")
        train_pct = st.slider(
            "Chronological Train Split (%)",
            min_value=50,
            max_value=95,
            value=int(prep_cfg.get("train_split", 80)),
            step=5,
            key="prep_train_split",
            help="Statistical parameters (mean, median, outlier thresholds) are fitted only on the training split.",
        )
        dup_default = prep_cfg.get("duplicate_strategy", DUPLICATE_STRATEGIES[1])
        dup_strategy = st.selectbox(
            "Duplicate Timestamp Strategy",
            options=DUPLICATE_STRATEGIES,
            index=DUPLICATE_STRATEGIES.index(dup_default) if dup_default in DUPLICATE_STRATEGIES else 1,
            key="prep_duplicate_strategy",
        )
        miss_default = prep_cfg.get("missing_strategy", MISSING_VALUE_STRATEGIES[4])
        missing_strategy = st.selectbox(
            "Missing Value Handling",
            options=MISSING_VALUE_STRATEGIES,
            index=MISSING_VALUE_STRATEGIES.index(miss_default) if miss_default in MISSING_VALUE_STRATEGIES else 4,
            key="prep_missing_strategy",
        )
        out_m_default = prep_cfg.get("outlier_method", OUTLIER_DETECTION_METHODS[0])
        outlier_method = st.selectbox(
            "Outlier Detection Method",
            options=OUTLIER_DETECTION_METHODS,
            index=OUTLIER_DETECTION_METHODS.index(out_m_default) if out_m_default in OUTLIER_DETECTION_METHODS else 0,
            key="prep_outlier_method",
        )
        if outlier_method == "IQR (Interquartile Range)":
            outlier_threshold = st.slider(
                "IQR Multiplier",
                min_value=1.0,
                max_value=4.0,
                value=float(prep_cfg.get("iqr_threshold", 1.5)),
                step=0.25,
                key="prep_iqr_threshold",
            )
            prep_cfg["iqr_threshold"] = float(outlier_threshold)
        else:
            outlier_threshold = st.slider(
                "Z-Score Threshold (Std. Dev.)",
                min_value=1.5,
                max_value=5.0,
                value=float(prep_cfg.get("z_threshold", 3.0)),
                step=0.25,
                key="prep_z_threshold",
            )
            prep_cfg["z_threshold"] = float(outlier_threshold)
        out_s_default = prep_cfg.get("outlier_strategy", OUTLIER_HANDLING_STRATEGIES[0])
        outlier_strategy = st.selectbox(
            "Outlier Handling Strategy",
            options=OUTLIER_HANDLING_STRATEGIES,
            index=OUTLIER_HANDLING_STRATEGIES.index(out_s_default) if out_s_default in OUTLIER_HANDLING_STRATEGIES else 0,
            key="prep_outlier_strategy",
        )

        prep_cfg.update(
            {
                "train_split": int(train_pct),
                "duplicate_strategy": dup_strategy,
                "missing_strategy": missing_strategy,
                "outlier_method": outlier_method,
                "outlier_strategy": outlier_strategy,
            }
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            apply_clicked = st.button(
                "Run Preprocessing",
                width="stretch",
                key="prep_apply_btn",
            )
        with btn_c2:
            reset_clicked = st.button(
                "Reset Output",
                disabled=st.session_state.get("preprocessing_result") is None,
                width="stretch",
                key="prep_reset_btn",
            )

        if reset_clicked:
            _clear_downstream_preprocessing_and_features()
            st.rerun()

        if apply_clicked:
            config = PreprocessingConfig(
                train_ratio=train_pct / 100.0,
                duplicate_strategy=dup_strategy,
                missing_strategy=missing_strategy,
                outlier_method=outlier_method,
                outlier_threshold=float(outlier_threshold),
                outlier_strategy=outlier_strategy,
            )
            try:
                with st.spinner("Running chronological data preprocessing..."):
                    result = run_preprocessing_pipeline(
                        raw_df=active_df,
                        date_column=date_col,
                        target_column=target_col,
                        config=config,
                    )
                st.session_state["preprocessing_result"] = result
                st.session_state["preprocessed_df"] = result.after_df
                st.session_state["preprocessed_train_df"] = result.train_df
                st.session_state["preprocessed_test_df"] = result.test_df
                st.session_state["preprocessing_error"] = None
                _clear_feature_engineering_state()
                if st.session_state.get("selected_model", "None Selected") == "None Selected":
                    st.session_state["forecasting_status"] = "Dataset Preprocessed"
                st.rerun()
            except Exception as exc:
                st.session_state["preprocessing_error"] = str(exc)

    prep_error = st.session_state.get("preprocessing_error")
    if prep_error:
        st.error(f"Preprocessing error: {prep_error}")

    result: Optional[PreprocessingResult] = st.session_state.get("preprocessing_result")

    with viz_col:
        if result is not None:
            fig = _build_preprocessing_chart(result)
            st.plotly_chart(fig, width="stretch", key="prep_comparison_chart")
        else:
            render_plotly_placeholder(
                title="Preprocessed Series & Outlier Detection",
                xaxis_title=date_col,
                yaxis_title=target_col,
                height=400,
                placeholder_note="Select preprocessing options on the left and click 'Run Preprocessing'",
                key="prep_comparison_chart",
            )

    if result is None:
        render_empty_state(
            icon="🧾",
            title="No Preprocessing Summary Yet",
            message="Click 'Run Preprocessing' to sort chronologically, inspect timestamp intervals, detect outliers, and generate a clean working dataset.",
        )
        return

    st.divider()
    st.subheader("Preprocessing Summary")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Original Row Count", f"{result.original_row_count:,}")
    s2.metric(
        "Missing Values Handled",
        f"{result.missing_values_handled:,}",
        f"Before: {result.missing_values_before:,} → After: {result.missing_values_after:,}",
    )
    s3.metric(
        "Duplicate Records Handled",
        f"{result.duplicate_records_handled:,}",
        f"Timestamps detected: {result.duplicate_timestamps_detected:,}",
    )
    s4.metric(
        "Outliers Detected",
        f"{result.outliers_detected:,}",
        f"Handled: {result.outliers_handled:,}",
    )
    s5.metric(
        "Final Row Count",
        f"{result.final_row_count:,}",
        f"Train: {len(result.train_df):,} • Test: {len(result.test_df):,}",
    )

    st.subheader("Timestamp Frequency & Interval Diagnostics")
    freq = result.frequency_report
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Inferred Frequency", freq.inferred_freq)
    f2.metric("Dominant Interval", freq.dominant_interval)
    f3.metric("Min / Max Interval", f"{freq.min_interval} / {freq.max_interval}")
    f4.metric("Irregular Intervals", f"{freq.irregular_interval_count:,}")

    if freq.irregular_interval_count > 0 and not freq.irregular_examples.empty:
        with st.expander(
            f"View Irregular Interval Examples ({min(len(freq.irregular_examples), 25)} shown)",
            expanded=False,
        ):
            st.dataframe(freq.irregular_examples, width="stretch", hide_index=True)

    with st.expander("Leakage Prevention & Audit Notes", expanded=False):
        st.write(f"- **Train/Test Split Cutoff:** `{result.split_cutoff_timestamp}`")
        if result.outlier_lower_bound is not None and result.outlier_upper_bound is not None:
            st.write(
                f"- **Outlier Bounds (Train Split Only):** "
                f"`[{result.outlier_lower_bound:.4f}, {result.outlier_upper_bound:.4f}]`"
            )
        if result.fitted_train_mean is not None:
            st.write(f"- **Fitted Train Mean (Target):** `{result.fitted_train_mean:.4f}`")
        if result.fitted_train_median is not None:
            st.write(f"- **Fitted Train Median (Target):** `{result.fitted_train_median:.4f}`")
        for note in result.notes:
            st.write(f"- {note}")

    st.subheader("Before & After Dataset Previews")
    tab_before, tab_after = st.tabs(
        [
            f"📄 Before Preprocessing ({result.original_row_count:,} rows)",
            f"✨ After Preprocessing ({result.final_row_count:,} rows)",
        ]
    )
    with tab_before:
        st.caption(
            f"Original uploaded copy (unchanged) • `{result.date_column}` dtype: `{result.before_df[result.date_column].dtype}`"
        )
        st.dataframe(result.before_df, width="stretch", height=300)
    with tab_after:
        st.caption(
            f"Cleaned, chronologically sorted working copy • `{result.date_column}` dtype: `{result.after_df[result.date_column].dtype}`"
        )
        st.dataframe(result.after_df, width="stretch", height=300)


def render_exploratory_data_analysis() -> None:
    """Render the interactive Exploratory Data Analysis (EDA) dashboard."""
    render_page_header(
        icon="📊",
        title="Exploratory Data Analysis",
        subtitle="Explore historical dynamics, distribution, trend, frequency-aware seasonality, and correlations.",
        badge_text="Step 3 • Exploratory Analysis",
    )
    render_active_dataset_banner()

    preprocessed_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")

    if preprocessed_df is None or not date_col or not target_col:
        render_empty_state(
            icon="📊",
            title="Preprocessed Dataset Required",
            message=(
                "Run Data Preprocessing first so EDA analyzes a clean, chronologically sorted "
                "dataset with validated timestamps and numerical target values."
            ),
            next_step="Go to Data Preprocessing and click 'Run Preprocessing'",
        )
        return

    dt_series = pd.to_datetime(preprocessed_df[date_col])
    min_date = dt_series.min().date()
    max_date = dt_series.max().date()

    eda_cfg = st.session_state.setdefault("eda_settings", {})
    preset_options = [
        "Full Range",
        "First Half (50%)",
        "Second Half (50%)",
        "Last 25%",
        "Custom Date Range",
    ]
    preset_default = eda_cfg.get("time_preset", "Full Range")

    st.subheader("Time-Based Filtering & Analysis Controls")
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1.4, 1, 1])

    with f_col1:
        preset = st.selectbox(
            "Time Window Preset",
            options=preset_options,
            index=preset_options.index(preset_default) if preset_default in preset_options else 0,
            key="eda_time_preset",
        )
        eda_cfg["time_preset"] = preset

    total_span = max_date - min_date
    if preset == "First Half (50%)":
        preset_start = min_date
        preset_end = min_date + (total_span / 2)
    elif preset == "Second Half (50%)":
        preset_start = min_date + (total_span / 2)
        preset_end = max_date
    elif preset == "Last 25%":
        preset_start = max_date - (total_span / 4)
        preset_end = max_date
    else:
        preset_start = min_date
        preset_end = max_date

    with f_col2:
        if preset == "Custom Date Range":
            selected_range = st.date_input(
                "Chart Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="eda_custom_date_range",
            )
            if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
                start_date, end_date = selected_range[0], selected_range[1]
            elif isinstance(selected_range, (tuple, list)) and len(selected_range) == 1:
                start_date = end_date = selected_range[0]
            else:
                start_date = end_date = selected_range
        else:
            start_date, end_date = preset_start, preset_end
            st.text_input(
                "Active Date Window",
                value=f"{start_date} to {end_date}",
                disabled=True,
                key="eda_active_window_display",
            )

    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    with f_col3:
        max_roll = max(2, min(90, len(preprocessed_df) // 2 if len(preprocessed_df) >= 4 else 2))
        default_roll = min(int(eda_cfg.get("rolling_window", 7)), max_roll)
        rolling_window = st.slider(
            "Rolling Window",
            min_value=2,
            max_value=max_roll,
            value=max(2, default_roll),
            key="eda_rolling_window",
        )
        eda_cfg["rolling_window"] = int(rolling_window)

    with f_col4:
        max_lag_cap = max(5, min(60, len(preprocessed_df) // 2))
        default_lags = min(int(eda_cfg.get("max_lags", 24)), max_lag_cap)
        max_lags = st.slider(
            "Max ACF/PACF Lags",
            min_value=5,
            max_value=max_lag_cap,
            value=max(5, default_lags),
            key="eda_max_lags",
        )
        eda_cfg["max_lags"] = int(max_lags)

    try:
        with st.spinner("Computing EDA statistics and visualizations..."):
            report: EDAReport = run_eda_analysis(
                preprocessed_df=preprocessed_df,
                date_column=date_col,
                target_column=target_col,
                start_date=pd.Timestamp(start_date),
                end_date=pd.Timestamp(end_date),
                rolling_window=int(rolling_window),
                max_lags=int(max_lags),
            )
            st.session_state["eda_report_cache"] = report
    except Exception as exc:
        st.error(f"EDA analysis error: {exc}")
        return

    if report.stats.count == 0:
        st.warning("No valid target observations fall inside the selected date range. Please widen the date filter.")
        return

    st.subheader(f"Target Variable Statistics ({target_col})")
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Observations", f"{report.stats.count:,}")
    s2.metric("Mean", f"{report.stats.mean:,.2f}" if report.stats.mean is not None else "—")
    s3.metric("Median", f"{report.stats.median:,.2f}" if report.stats.median is not None else "—")
    s4.metric("Minimum", f"{report.stats.minimum:,.2f}" if report.stats.minimum is not None else "—")
    s5.metric("Maximum", f"{report.stats.maximum:,.2f}" if report.stats.maximum is not None else "—")
    s6.metric("Std. Deviation", f"{report.stats.std_dev:,.2f}" if report.stats.std_dev is not None else "—")

    tab_hist, tab_dist, tab_rolling, tab_seasonality, tab_acf, tab_corr = st.tabs(
        [
            "📈 Historical & Trend",
            "📦 Distribution & Outliers",
            "📉 Rolling Mean & Std",
            "🌊 Seasonality",
            "🔁 Autocorrelation",
            "🔥 Correlation Heatmap",
        ]
    )

    with tab_hist:
        show_trend = st.checkbox(
            "Overlay Linear Trend Line",
            value=True,
            key="eda_show_trend_line",
        )
        fig_hist = build_historical_line_chart(report, show_trend=show_trend)
        st.plotly_chart(fig_hist, width="stretch", key="eda_historical_line_chart")
        if report.trend.available:
            t1, t2, t3 = st.columns(3)
            t1.metric("Trend Direction", report.trend.direction)
            t2.metric(
                "Slope per Step",
                f"{report.trend.slope_per_step:+.4f}" if report.trend.slope_per_step is not None else "—",
            )
            t3.metric(
                "Fitted Span Change",
                f"{report.trend.percent_change:+.2f}%" if report.trend.percent_change is not None else "N/A",
            )
        else:
            st.info(report.trend.reason)

    with tab_dist:
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                build_distribution_histogram(report),
                width="stretch",
                key="eda_histogram_chart",
            )
        with d2:
            st.plotly_chart(
                build_outlier_boxplot(report),
                width="stretch",
                key="eda_boxplot_chart",
            )
        st.caption(
            f"IQR-flagged outliers in the selected range: **{report.stats.iqr_outlier_count:,}** "
            f"(out of {report.stats.count:,} observations)."
        )

    with tab_rolling:
        st.plotly_chart(
            build_rolling_stats_chart(report),
            width="stretch",
            key="eda_rolling_stats_chart",
        )
        with st.expander("Static Diagnostic Summary (Matplotlib)", expanded=False):
            mpl_fig = build_matplotlib_diagnostic_figure(report)
            try:
                st.pyplot(mpl_fig, width="stretch")
            finally:
                plt.close(mpl_fig)

    with tab_seasonality:
        seas = report.seasonality
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Detected Cadence", seas.detected_frequency_label)
        sc2.metric("Seasonal Period", str(seas.seasonal_period) if seas.seasonal_period else "N/A")
        sc3.metric(
            "Seasonal Strength",
            f"{seas.seasonal_strength * 100:.1f}%" if seas.seasonal_strength is not None else "N/A",
        )

        if seas.available:
            st.plotly_chart(
                build_decomposition_chart(report),
                width="stretch",
                key="eda_decomposition_chart",
            )
        else:
            st.info(seas.reason)

        if seas.grouped_profile is not None:
            st.plotly_chart(
                build_seasonal_profile_chart(report),
                width="stretch",
                key="eda_seasonal_profile_chart",
            )

    with tab_acf:
        if report.autocorrelation.available:
            st.plotly_chart(
                build_autocorrelation_chart(report),
                width="stretch",
                key="eda_acf_pacf_chart",
            )
            if report.autocorrelation.strongest_lag is not None:
                st.caption(
                    f"Strongest non-zero lag: **Lag {report.autocorrelation.strongest_lag}** "
                    f"(ACF = {report.autocorrelation.strongest_acf:+.3f}, "
                    f"95% confidence bound = ±{report.autocorrelation.confidence_bound:.3f})."
                )
        else:
            st.info(report.autocorrelation.reason)

    with tab_corr:
        if report.correlation_matrix is not None:
            st.plotly_chart(
                build_correlation_heatmap(report.correlation_matrix),
                width="stretch",
                key="eda_corr_heatmap_chart",
            )
        else:
            render_empty_state(
                icon="🔥",
                title="Insufficient Numerical Variables for Correlation Heatmap",
                message="At least two non-constant numerical columns are required to compute a Pearson correlation matrix.",
            )

    st.divider()
    st.subheader("Key Analytical Observations")
    for bullet in report.observations_summary:
        st.markdown(f"- {bullet}")


def _build_feature_correlation_chart(fe_result: FeatureEngineeringResult) -> go.Figure:
    """Plot Pearson correlation between engineered features and target (fitted on X_train only)."""
    corrs = fe_result.feature_target_correlations
    colors = [PALETTE["accent"] if val >= 0 else PALETTE["warning"] for val in corrs.values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(corrs.values),
                y=list(corrs.index),
                orientation="h",
                marker_color=colors,
                name="Correlation with Target",
            )
        ]
    )
    fig.update_layout(
        title=f"Feature-to-Target Correlation on X_train ({fe_result.target_column})",
        template="plotly_white",
        height=max(360, min(640, 26 * len(corrs) + 120)),
        margin=dict(l=140, r=24, t=54, b=40),
        xaxis=dict(title="Pearson Correlation (r)", range=[-1.05, 1.05]),
        yaxis=dict(title="Engineered Feature", autorange="reversed"),
    )
    return fig


def render_feature_engineering() -> None:
    """Render the Feature Engineering section with lag, rolling, date, and ML split preparation."""
    render_page_header(
        icon="⚙️",
        title="Feature Engineering",
        subtitle="Create leakage-safe lag, shifted rolling, calendar, and numerical features for ML forecasting.",
        badge_text="Step 4 • Feature Engineering",
    )
    render_active_dataset_banner()

    preprocessed_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")
    prep_result: Optional[PreprocessingResult] = st.session_state.get("preprocessing_result")

    if preprocessed_df is None or not date_col or not target_col:
        render_empty_state(
            icon="⚙️",
            title="Preprocessed Dataset Required",
            message=(
                "Run Data Preprocessing first so Feature Engineering operates on a clean, "
                "chronologically sorted dataset without modifying raw uploaded data."
            ),
            next_step="Go to Data Preprocessing and click 'Run Preprocessing'",
        )
        return

    extra_numeric_options = get_available_numeric_predictors(
        preprocessed_df,
        date_column=date_col,
        target_column=target_col,
    )

    fe_cfg = st.session_state.setdefault("feature_engineering_settings", {})
    lag_defaults = [x for x in fe_cfg.get("lags", [1, 2, 3, 7]) if x in DEFAULT_LAG_OPTIONS]
    win_defaults = [x for x in fe_cfg.get("rolling_windows", [3, 7]) if x in DEFAULT_ROLLING_WINDOWS]
    stat_defaults = [x for x in fe_cfg.get("rolling_stats", list(ROLLING_STAT_OPTIONS)) if x in ROLLING_STAT_OPTIONS]
    date_defaults = [x for x in fe_cfg.get("date_features", ["Year", "Month", "Day", "Day of week", "Quarter"]) if x in DATE_FEATURE_OPTIONS]
    saved_extra = fe_cfg.get("extra_numeric")
    extra_defaults = (
        [c for c in saved_extra if c in extra_numeric_options]
        if saved_extra is not None
        else extra_numeric_options
    )

    cfg_col, chart_col = st.columns([1, 2])
    with cfg_col:
        st.subheader("Feature Generators")
        selected_lags = st.multiselect(
            "Lag Features (Past Steps)",
            options=list(DEFAULT_LAG_OPTIONS),
            default=lag_defaults,
            key="fe_lags",
            help="Lag k uses target value at t - k (strictly past observations).",
        )
        selected_windows = st.multiselect(
            "Rolling Window Sizes",
            options=list(DEFAULT_ROLLING_WINDOWS),
            default=win_defaults,
            key="fe_rolling_windows",
            help="Rolling statistics are computed on shifted values (t - 1 and earlier) to prevent target leakage.",
        )
        selected_stats = st.multiselect(
            "Rolling Statistics",
            options=list(ROLLING_STAT_OPTIONS),
            default=stat_defaults,
            key="fe_rolling_stats",
        )
        selected_date_features = st.multiselect(
            "Date-Based Features",
            options=list(DATE_FEATURE_OPTIONS),
            default=date_defaults,
            key="fe_calendar",
        )

        if extra_numeric_options:
            selected_extra = st.multiselect(
                "Additional Numerical Variables",
                options=extra_numeric_options,
                default=extra_defaults,
                key="fe_extra_numeric",
            )
            lag_extra = st.checkbox(
                "Lag extra numerical variables by 1 step (prevent contemporaneous leakage)",
                value=bool(fe_cfg.get("lag_extra_numeric", True)),
                key="fe_lag_extra_numeric",
            )
        else:
            selected_extra = []
            lag_extra = True
            st.caption("No additional numerical predictor columns found in this dataset.")

        miss_row_default = fe_cfg.get("missing_row_strategy", FE_MISSING_ROW_STRATEGIES[0])
        missing_row_strategy = st.selectbox(
            "Warm-up Missing Rows Handling",
            options=list(FE_MISSING_ROW_STRATEGIES),
            index=list(FE_MISSING_ROW_STRATEGIES).index(miss_row_default) if miss_row_default in FE_MISSING_ROW_STRATEGIES else 0,
            key="fe_missing_row_strategy",
        )
        scaler_default = fe_cfg.get("scaler_name", SCALER_OPTIONS[0])
        scaler_name = st.selectbox(
            "Feature Scaling (Fit on X_train Only)",
            options=list(SCALER_OPTIONS),
            index=list(SCALER_OPTIONS).index(scaler_default) if scaler_default in SCALER_OPTIONS else 0,
            key="fe_scaler",
        )

        fe_cfg.update(
            {
                "lags": list(selected_lags),
                "rolling_windows": list(selected_windows),
                "rolling_stats": list(selected_stats),
                "date_features": list(selected_date_features),
                "extra_numeric": list(selected_extra),
                "lag_extra_numeric": bool(lag_extra),
                "missing_row_strategy": missing_row_strategy,
                "scaler_name": scaler_name,
            }
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            gen_clicked = st.button(
                "Generate Features",
                width="stretch",
                key="fe_generate_btn",
            )
        with btn_c2:
            reset_clicked = st.button(
                "Reset Features",
                disabled=st.session_state.get("feature_engineering_result") is None,
                width="stretch",
                key="fe_reset_btn",
            )

        if reset_clicked:
            _clear_feature_engineering_state()
            st.rerun()

        if gen_clicked:
            cutoff_ts = prep_result.split_cutoff_timestamp if prep_result is not None else None
            train_ratio = (
                len(prep_result.train_df) / max(1, len(prep_result.after_df))
                if prep_result is not None
                else 0.80
            )
            config = FeatureEngineeringConfig(
                lags=tuple(int(x) for x in selected_lags),
                rolling_windows=tuple(int(x) for x in selected_windows),
                rolling_stats=tuple(selected_stats),
                date_features=tuple(selected_date_features),
                extra_numeric_cols=tuple(selected_extra),
                lag_extra_numeric=bool(lag_extra),
                missing_row_strategy=missing_row_strategy,
                scaler_name=scaler_name,
                train_ratio=float(train_ratio),
            )
            try:
                with st.spinner("Generating lag, rolling, and date-based features..."):
                    fe_res = generate_features(
                        preprocessed_df=preprocessed_df,
                        date_column=date_col,
                        target_column=target_col,
                        config=config,
                        split_cutoff_timestamp=cutoff_ts,
                    )
                st.session_state["feature_engineering_result"] = fe_res
                st.session_state["feature_engineering_error"] = None
                st.session_state["X_train"] = fe_res.X_train
                st.session_state["y_train"] = fe_res.y_train
                st.session_state["X_test"] = fe_res.X_test
                st.session_state["y_test"] = fe_res.y_test
                if st.session_state.get("selected_model", "None Selected") == "None Selected":
                    st.session_state["forecasting_status"] = "Features Engineered"
                st.rerun()
            except Exception as exc:
                st.session_state["feature_engineering_error"] = str(exc)

    fe_error = st.session_state.get("feature_engineering_error")
    if fe_error:
        st.error(f"Feature engineering error: {fe_error}")

    fe_result: Optional[FeatureEngineeringResult] = st.session_state.get(
        "feature_engineering_result"
    )

    with chart_col:
        if fe_result is not None:
            st.plotly_chart(
                _build_feature_correlation_chart(fe_result),
                width="stretch",
                key="fe_importance_chart",
            )
        else:
            render_plotly_placeholder(
                title="Feature-to-Target Correlation (Train Split Only)",
                xaxis_title="Pearson Correlation (r)",
                yaxis_title="Engineered Feature",
                height=380,
                placeholder_note="Select feature options on the left and click 'Generate Features'",
                key="fe_importance_chart",
            )

    if fe_result is None:
        render_empty_state(
            icon="📋",
            title="No Engineered Features Generated Yet",
            message=(
                "Configure lags, shifted rolling statistics, calendar attributes, and scaling "
                "on the left, then click 'Generate Features' to build X and y matrices."
            ),
        )
        return

    st.divider()
    st.subheader("Feature Engineering Summary & ML Readiness")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Input Features (X)", f"{len(fe_result.feature_names)}")
    k2.metric("Final Rows", f"{fe_result.rows_after:,}")
    k3.metric(
        "Warm-up Rows Removed",
        f"{fe_result.warmup_rows_removed:,}",
        f"From {fe_result.rows_before_warmup_drop:,} rows",
    )
    k4.metric(
        "X_train / X_test Shape",
        f"{fe_result.X_train.shape[0]:,} / {fe_result.X_test.shape[0]:,}",
        f"{fe_result.scaler_name.split(' ')[0]} scaler",
    )

    with st.expander("Model-Specific Feature Preparation & Leakage Safeguards", expanded=False):
        st.write(f"- **Chronological Train Cutoff:** `{fe_result.split_cutoff_timestamp}`")
        st.write("- **Rolling Statistics Leakage Protection:** Computed strictly on `target.shift(1)` (past values only).")
        for model_family, note in fe_result.model_readiness_notes.items():
            st.write(f"- **{model_family}:** {note}")

    st.subheader("Generated Features & ML Input/Target Matrices")
    tab_all, tab_train, tab_test = st.tabs(
        [
            f"📋 Engineered Feature Table ({fe_result.rows_after:,} rows)",
            f"🧠 X_train & y_train ({len(fe_result.X_train):,} rows)",
            f"🧪 X_test & y_test ({len(fe_result.X_test):,} rows)",
        ]
    )
    with tab_all:
        st.dataframe(fe_result.feature_table, width="stretch", height=320)
    with tab_train:
        train_preview = pd.concat(
            [
                fe_result.train_timestamps.rename(fe_result.date_column),
                fe_result.y_train.rename(fe_result.target_column),
                fe_result.X_train,
            ],
            axis=1,
        )
        st.dataframe(train_preview, width="stretch", height=300)
    with tab_test:
        test_preview = pd.concat(
            [
                fe_result.test_timestamps.rename(fe_result.date_column),
                fe_result.y_test.rename(fe_result.target_column),
                fe_result.X_test,
            ],
            axis=1,
        )
        st.dataframe(test_preview, width="stretch", height=300)
