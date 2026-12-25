"""
Reusable UI components for the Time Series Forecasting Streamlit dashboard.
"""

from __future__ import annotations

import html
import sys
from typing import Dict, Iterable, Optional

import plotly.graph_objects as go
import streamlit as st

from frontend.state import PageSpec
from frontend.styles import PALETTE


def render_app_header(title: str, description: str) -> None:
    """Render the top application banner with project title and short description."""
    safe_title = html.escape(title)
    safe_desc = html.escape(description)
    st.markdown(
        f"""
        <div class="tsf-hero">
            <div class="tsf-hero-badge">Time Series Analytics &amp; Forecasting Studio</div>
            <h1>📈 {safe_title}</h1>
            <p>{safe_desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_cards() -> None:
    """Render the four dashboard summary KPI cards using current session state."""
    total_datasets = st.session_state.get("total_datasets", 0)
    selected_model = str(st.session_state.get("selected_model", "None Selected"))
    forecasting_status = str(st.session_state.get("forecasting_status", "Not Started"))
    last_prediction_status = str(
        st.session_state.get("last_prediction_status", "No Runs Yet")
    )

    active_meta = st.session_state.get("active_dataset_meta")
    validation_report = st.session_state.get("dataset_validation_report")
    if active_meta:
        dataset_sub = f"Active: {active_meta['filename']}"
    elif total_datasets:
        dataset_sub = "Sample CSVs ready in datasets/"
    else:
        dataset_sub = "No datasets available yet"

    if validation_report is not None:
        status_sub = (
            f"Validated: {validation_report.date_column} → {validation_report.target_column}"
            if validation_report.is_valid
            else "Dataset validation requires attention"
        )
    else:
        status_sub = "Upload or load a dataset to begin"

    cards = [
        {
            "icon": "🗂️",
            "label": "Total Datasets",
            "value": str(total_datasets),
            "sub": dataset_sub,
            "color": PALETTE["accent"],
        },
        {
            "icon": "🤖",
            "label": "Selected Forecasting Model",
            "value": selected_model,
            "sub": "Configured in Model Training" if selected_model != "None Selected" else "Awaiting model selection",
            "color": PALETTE["highlight"],
        },
        {
            "icon": "⚡",
            "label": "Forecasting Status",
            "value": forecasting_status,
            "sub": status_sub,
            "color": PALETTE["success"] if validation_report and validation_report.is_valid else PALETTE["warning"],
        },
        {
            "icon": "🕒",
            "label": "Last Prediction Status",
            "value": last_prediction_status,
            "sub": "No forecast jobs executed",
            "color": PALETTE["neutral"],
        },
    ]

    cols = st.columns(4)
    for col, card in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="tsf-kpi-card" style="border-top-color: {card['color']};">
                    <div class="tsf-kpi-label">{card['icon']} {html.escape(card['label'])}</div>
                    <div class="tsf-kpi-value">{html.escape(card['value'])}</div>
                    <div class="tsf-kpi-sub">{html.escape(card['sub'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_page_header(
    icon: str,
    title: str,
    subtitle: str,
    badge_text: str = "UI Ready • Backend Pending",
) -> None:
    """Render a consistent section header with icon, title, subtitle, and status pill."""
    st.markdown(
        f"""
        <div class="tsf-section-header">
            <div>
                <div class="tsf-section-title">{html.escape(icon)} {html.escape(title)}</div>
                <p class="tsf-section-subtitle">{html.escape(subtitle)}</p>
            </div>
            <span class="tsf-status-pill">{html.escape(badge_text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    icon: str,
    title: str,
    message: str,
    next_step: Optional[str] = None,
) -> None:
    """Render a clean, honest empty-state card with no fake data."""
    next_html = (
        f'<div class="tsf-empty-next">{html.escape(next_step)}</div>'
        if next_step
        else ""
    )
    st.markdown(
        f"""
        <div class="tsf-empty-state">
            <div class="tsf-empty-icon">{html.escape(icon)}</div>
            <div class="tsf-empty-title">{html.escape(title)}</div>
            <div class="tsf-empty-msg">{html.escape(message)}</div>
            {next_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_plotly_placeholder(
    title: str,
    xaxis_title: str = "Timestamp",
    yaxis_title: str = "Value",
    height: int = 360,
    placeholder_note: str = "Interactive Plotly Chart Placeholder — Awaiting Dataset & Backend Output",
) -> go.Figure:
    """Create a clean, empty interactive Plotly figure without fake series data."""
    fig = go.Figure()
    fig.add_annotation(
        text=placeholder_note,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=PALETTE["text_muted"]),
        bgcolor=PALETTE["bg_subtle"],
        bordercolor=PALETTE["border"],
        borderwidth=1,
        borderpad=10,
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text_primary"])),
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=24, t=52, b=40),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor=PALETTE["border"],
            zeroline=False,
            range=[0, 10],
            showticklabels=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=PALETTE["border"],
            zeroline=False,
            range=[0, 10],
            showticklabels=False,
        ),
        paper_bgcolor=PALETTE["bg_card"],
        plot_bgcolor=PALETTE["bg_card"],
    )
    return fig


def render_plotly_placeholder(
    title: str,
    xaxis_title: str = "Timestamp",
    yaxis_title: str = "Value",
    height: int = 360,
    placeholder_note: str = "Interactive Plotly Chart Placeholder — Awaiting Dataset & Backend Output",
    key: Optional[str] = None,
) -> None:
    """Render a responsive interactive Plotly placeholder chart."""
    fig = build_plotly_placeholder(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        placeholder_note=placeholder_note,
    )
    st.plotly_chart(fig, width="stretch", key=key)


def render_sidebar_navigation(
    pages: Iterable[PageSpec],
    package_status: Dict[str, str],
) -> str:
    """Render the sidebar navigation menu and environment check."""
    page_list = list(pages)
    titles = [spec.title for spec in page_list]
    label_map = {spec.title: spec.label for spec in page_list}

    with st.sidebar:
        st.markdown(
            """
            <div class="tsf-sidebar-brand">
                <div class="tsf-sidebar-brand-title">📈 Forecasting Studio</div>
                <div class="tsf-sidebar-brand-sub">ML &amp; Deep Learning Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_page = st.session_state.get("active_page", titles[0])
        if current_page not in titles:
            current_page = titles[0]

        selected_title = st.radio(
            label="Navigation",
            options=titles,
            index=titles.index(current_page),
            format_func=lambda title: label_map[title],
            key="sidebar_nav_radio",
        )
        st.session_state["active_page"] = selected_title

        st.divider()
        st.caption("Workspace Summary")
        active_meta = st.session_state.get("active_dataset_meta")
        active_name = active_meta["filename"] if active_meta else "None"
        st.text(f"Datasets: {st.session_state.get('total_datasets', 0)}")
        st.text(f"Active Data: {active_name}")
        st.text(f"Model: {st.session_state.get('selected_model', 'None Selected')}")
        st.text(f"Status: {st.session_state.get('forecasting_status', 'Not Started')}")

        st.divider()
        st.subheader("Environment Check")
        st.caption(f"Python {sys.version.split()[0]}")
        missing = [
            pkg
            for pkg, ver in package_status.items()
            if ver in ("Not installed", "Error")
        ]
        if missing:
            st.warning(f"Missing packages: {', '.join(missing)}")
        else:
            st.success("All core packages verified.")

        with st.expander("Installed Package Versions", expanded=False):
            for pkg, ver in package_status.items():
                st.text(f"{pkg}: {ver}")

    return selected_title
