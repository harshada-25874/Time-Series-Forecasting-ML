"""
Home Dashboard page view for Time Series Forecasting Using Machine Learning.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components import (
    render_empty_state,
    render_page_header,
    render_plotly_placeholder,
)
from frontend.state import PAGE_SPECS
from frontend.styles import PALETTE


def _navigate_to(page_title: str) -> None:
    """Callback to synchronize active page and sidebar navigation selection."""
    st.session_state["active_page"] = page_title
    st.session_state["sidebar_nav_radio"] = page_title


def _stage_completion_map() -> Dict[str, str]:
    """Derive live pipeline completion status labels from session state."""
    has_dataset = st.session_state.get("active_dataset_df") is not None
    val_rep = st.session_state.get("dataset_validation_report")
    is_valid_ds = bool(has_dataset and val_rep is not None and val_rep.is_valid)
    has_prep = st.session_state.get("preprocessed_df") is not None
    has_eda = st.session_state.get("eda_report_cache") is not None
    has_fe = st.session_state.get("feature_engineering_result") is not None
    has_trained = bool(st.session_state.get("trained_models"))
    has_comp = st.session_state.get("model_comparison_report") is not None
    has_forecast = st.session_state.get("future_forecast_result") is not None
    has_report = st.session_state.get("last_report_artifact") is not None

    return {
        "upload": "Completed" if is_valid_ds else ("Needs Fix" if has_dataset else "Pending"),
        "preprocessing": "Completed" if has_prep else "Pending",
        "eda": "Completed" if has_eda else "Pending",
        "features": "Completed" if has_fe else "Pending",
        "training": "Completed" if has_trained else "Pending",
        "comparison": "Completed" if has_comp else "Pending",
        "forecasting": "Completed" if has_forecast else "Pending",
        "reports": "Completed" if has_report else "Pending",
    }


def _build_home_overview_chart() -> Optional[go.Figure]:
    """Render an overview Plotly figure from real active/preprocessed/forecast data when available."""
    ff_res = st.session_state.get("future_forecast_result")
    prep_df: Optional[pd.DataFrame] = st.session_state.get("preprocessed_df")
    active_df: Optional[pd.DataFrame] = st.session_state.get("active_dataset_df")
    date_col: Optional[str] = st.session_state.get("selected_date_col")
    target_col: Optional[str] = st.session_state.get("selected_target_col")

    if ff_res is not None:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=ff_res.historical_timestamps.iloc[-120:],
                y=ff_res.historical_values[-120:],
                mode="lines",
                name="Historical Actuals",
                line=dict(color=PALETTE["primary"], width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ff_res.future_timestamps,
                y=ff_res.forecast_values,
                mode="lines+markers",
                name=f"Future Forecast ({ff_res.model_name})",
                line=dict(color=PALETTE["success"], width=2.2, dash="dash"),
            )
        )
        fig.update_layout(
            title=f"Active Workspace Series & Latest Forecast ({ff_res.target_column})",
            template="plotly_white",
            height=360,
            margin=dict(l=40, r=24, t=52, b=36),
            xaxis_title=ff_res.date_column,
            yaxis_title=ff_res.target_column,
            hovermode="x unified",
        )
        return fig

    source_df = prep_df if prep_df is not None else active_df
    if source_df is None or not date_col or not target_col:
        return None
    if date_col not in source_df.columns or target_col not in source_df.columns:
        return None

    try:
        plot_df = source_df[[date_col, target_col]].copy()
        plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
        plot_df[target_col] = pd.to_numeric(plot_df[target_col], errors="coerce")
        plot_df = plot_df.dropna().sort_values(by=date_col, kind="mergesort")
        if plot_df.empty:
            return None
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=plot_df[date_col],
                    y=plot_df[target_col],
                    mode="lines",
                    name=target_col,
                    line=dict(color=PALETTE["accent"], width=2),
                )
            ]
        )
        stage_label = "Preprocessed Series" if prep_df is not None else "Uploaded Series"
        fig.update_layout(
            title=f"{stage_label}: {target_col}",
            template="plotly_white",
            height=360,
            margin=dict(l=40, r=24, t=52, b=36),
            xaxis_title=date_col,
            yaxis_title=target_col,
            hovermode="x unified",
        )
        return fig
    except Exception:
        return None


def render_home_dashboard(base_dir: Path, dir_status: Dict[str, bool]) -> None:
    """Render the Home Dashboard view with live workflow status and quick navigation."""
    render_page_header(
        icon="🏠",
        title="Home Dashboard",
        subtitle="Central overview of your integrated time series forecasting workflow and workspace readiness.",
        badge_text="End-to-End Pipeline Integrated",
    )

    st.subheader("Forecasting Pipeline Overview")
    workflow_pages = [spec for spec in PAGE_SPECS if spec.key != "home"]
    stage_status = _stage_completion_map()

    for row_start in range(0, len(workflow_pages), 4):
        row_items = workflow_pages[row_start : row_start + 4]
        cols = st.columns(4)
        for col, spec in zip(cols, row_items):
            status_txt = stage_status.get(spec.key, "Pending")
            badge_bg = "#DCFCE7" if status_txt == "Completed" else ("#FEF3C7" if status_txt == "Needs Fix" else "#F1F5F9")
            badge_fg = "#065F46" if status_txt == "Completed" else ("#92400E" if status_txt == "Needs Fix" else "#475569")
            with col:
                st.markdown(
                    f"""
                    <div class="tsf-stage-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; margin-bottom:0.35rem;">
                            <div class="tsf-stage-title" style="margin:0;">{html.escape(spec.icon)} {html.escape(spec.title)}</div>
                            <span style="font-size:0.72rem; font-weight:600; padding:0.15rem 0.5rem; border-radius:999px; background:{badge_bg}; color:{badge_fg};">{html.escape(status_txt)}</span>
                        </div>
                        <div class="tsf-stage-desc">{html.escape(spec.description)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Open {spec.title}",
                    key=f"quick_nav_{spec.key}",
                    on_click=_navigate_to,
                    args=(spec.title,),
                    width="stretch",
                )

    st.divider()

    left_col, right_col = st.columns([2, 1])
    with left_col:
        overview_fig = _build_home_overview_chart()
        if overview_fig is not None:
            st.plotly_chart(overview_fig, width="stretch", key="home_overview_chart")
        else:
            render_plotly_placeholder(
                title="Time Series Overview & Forecast Workspace",
                xaxis_title="Time Index",
                yaxis_title="Target Metric",
                height=360,
                placeholder_note="No dataset loaded — upload a time series dataset to visualize series & forecasts",
                key="home_overview_chart",
            )

    with right_col:
        st.subheader("Workspace Readiness")
        missing_dirs = [name for name, exists in dir_status.items() if not exists]
        if missing_dirs:
            st.warning(f"Missing project directories: {', '.join(missing_dirs)}")
        else:
            st.success("All core project folders verified.")

        completed_cnt = sum(1 for v in stage_status.values() if v == "Completed")
        st.metric("Pipeline Stages Completed", f"{completed_cnt} / {len(stage_status)}")

        if st.session_state.get("active_dataset_df") is None:
            render_empty_state(
                icon="🧭",
                title="Start Your Forecasting Workflow",
                message="Upload a CSV dataset or load one of the sample datasets to begin preprocessing, analysis, model training, and forecasting.",
                next_step="Next: Open Dataset Upload",
            )
        else:
            meta = st.session_state.get("active_dataset_meta") or {}
            st.info(
                f"**Active Dataset:** `{meta.get('filename', 'N/A')}`\n\n"
                f"**Date Column:** `{st.session_state.get('selected_date_col')}`\n\n"
                f"**Target Column:** `{st.session_state.get('selected_target_col')}`\n\n"
                f"**Trained Models:** `{len(st.session_state.get('trained_models') or {})}`"
            )
