"""
Centralized color palette, Plotly styling defaults, and responsive CSS for the dashboard.
"""

from __future__ import annotations

import streamlit as st

PALETTE: dict[str, str] = {
    "primary": "#1E3A8A",       # Deep Navy
    "accent": "#2563EB",        # Royal Blue
    "highlight": "#0EA5E9",     # Sky Cyan
    "bg_canvas": "#F8FAFC",     # Light Slate Canvas
    "bg_card": "#FFFFFF",       # Pure White Card
    "bg_subtle": "#F1F5F9",     # Subtle Surface
    "border": "#E2E8F0",        # Soft Border
    "text_primary": "#0F172A",  # Slate 900
    "text_muted": "#475569",    # Slate 600
    "success": "#059669",       # Emerald
    "warning": "#D97706",       # Amber
    "neutral": "#64748B",       # Slate 500
}


def inject_custom_css() -> None:
    """Inject clean, responsive CSS styling for the Streamlit dashboard."""
    st.markdown(
        f"""
        <style>
            /* Main container spacing */
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1400px;
            }}

            /* Hero / Project Header */
            .tsf-hero {{
                background: linear-gradient(135deg, {PALETTE["primary"]} 0%, {PALETTE["accent"]} 100%);
                color: #FFFFFF;
                padding: 1.35rem 1.75rem;
                border-radius: 14px;
                margin-bottom: 1.15rem;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
            }}
            .tsf-hero-badge {{
                display: inline-block;
                background: rgba(255, 255, 255, 0.16);
                color: #E0F2FE;
                font-size: 0.75rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                margin-bottom: 0.55rem;
            }}
            .tsf-hero h1 {{
                margin: 0 0 0.35rem 0;
                font-size: 1.65rem;
                font-weight: 700;
                color: #FFFFFF;
                line-height: 1.25;
            }}
            .tsf-hero p {{
                margin: 0;
                font-size: 0.95rem;
                color: #E2E8F0;
                line-height: 1.5;
            }}

            /* KPI Summary Cards */
            .tsf-kpi-card {{
                background-color: {PALETTE["bg_card"]};
                border: 1px solid {PALETTE["border"]};
                border-top: 3px solid {PALETTE["accent"]};
                border-radius: 12px;
                padding: 0.95rem 1.1rem;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
                height: 100%;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }}
            .tsf-kpi-card:hover {{
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
            }}
            .tsf-kpi-label {{
                font-size: 0.78rem;
                font-weight: 600;
                color: {PALETTE["text_muted"]};
                text-transform: uppercase;
                letter-spacing: 0.03em;
                margin-bottom: 0.4rem;
            }}
            .tsf-kpi-value {{
                font-size: 1.18rem;
                font-weight: 700;
                color: {PALETTE["text_primary"]};
                margin-bottom: 0.25rem;
                word-break: break-word;
            }}
            .tsf-kpi-sub {{
                font-size: 0.78rem;
                color: {PALETTE["neutral"]};
            }}

            /* Section Header Banner */
            .tsf-section-header {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                background-color: {PALETTE["bg_subtle"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 12px;
                padding: 0.95rem 1.25rem;
                margin: 0.75rem 0 1.1rem 0;
            }}
            .tsf-section-title {{
                margin: 0;
                font-size: 1.25rem;
                font-weight: 700;
                color: {PALETTE["text_primary"]};
            }}
            .tsf-section-subtitle {{
                margin: 0.2rem 0 0 0;
                font-size: 0.9rem;
                color: {PALETTE["text_muted"]};
            }}
            .tsf-status-pill {{
                display: inline-block;
                background-color: #DBEAFE;
                color: {PALETTE["primary"]};
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.3rem 0.75rem;
                border-radius: 999px;
                border: 1px solid #BFDBFE;
                white-space: nowrap;
            }}

            /* Empty State Box */
            .tsf-empty-state {{
                background-color: {PALETTE["bg_card"]};
                border: 1px dashed #CBD5E1;
                border-radius: 12px;
                padding: 1.5rem 1.25rem;
                text-align: center;
                margin: 0.5rem 0 1rem 0;
            }}
            .tsf-empty-icon {{
                font-size: 1.85rem;
                margin-bottom: 0.45rem;
            }}
            .tsf-empty-title {{
                font-size: 1.02rem;
                font-weight: 600;
                color: {PALETTE["text_primary"]};
                margin-bottom: 0.3rem;
            }}
            .tsf-empty-msg {{
                font-size: 0.9rem;
                color: {PALETTE["text_muted"]};
                max-width: 640px;
                margin: 0 auto;
                line-height: 1.5;
            }}
            .tsf-empty-next {{
                margin-top: 0.65rem;
                font-size: 0.82rem;
                font-weight: 600;
                color: {PALETTE["accent"]};
            }}

            /* Workflow Stage Card */
            .tsf-stage-card {{
                background-color: {PALETTE["bg_card"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 10px;
                padding: 0.9rem 1rem;
                height: 100%;
                margin-bottom: 0.5rem;
            }}
            .tsf-stage-title {{
                font-size: 0.95rem;
                font-weight: 600;
                color: {PALETTE["text_primary"]};
                margin-bottom: 0.25rem;
            }}
            .tsf-stage-desc {{
                font-size: 0.84rem;
                color: {PALETTE["text_muted"]};
                line-height: 1.45;
            }}

            /* Sidebar brand block */
            .tsf-sidebar-brand {{
                padding: 0.6rem 0.75rem;
                border-radius: 10px;
                background: {PALETTE["bg_subtle"]};
                border: 1px solid {PALETTE["border"]};
                margin-bottom: 0.75rem;
            }}
            .tsf-sidebar-brand-title {{
                font-size: 0.95rem;
                font-weight: 700;
                color: {PALETTE["primary"]};
                margin-bottom: 0.15rem;
            }}
            .tsf-sidebar-brand-sub {{
                font-size: 0.78rem;
                color: {PALETTE["text_muted"]};
            }}

            /* Responsive adjustments for smaller viewports */
            @media (max-width: 768px) {{
                .tsf-hero h1 {{
                    font-size: 1.35rem;
                }}
                .tsf-kpi-card {{
                    margin-bottom: 0.65rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
