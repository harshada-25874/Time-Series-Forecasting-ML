"""
Interactive Plotly chart builders for the Model Evaluation and Comparison page.
"""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.model_evaluator import ModelComparisonReport, ModelEvaluationEntry
from frontend.styles import PALETTE


def build_metric_comparison_chart(report: ModelComparisonReport) -> go.Figure:
    """Plot evaluated models ranked by the selected evaluation metric (lowest wins)."""
    metric = report.selected_metric
    evaluated = [e for e in report.entries if e.status == "Evaluated"]

    def _get_val(entry: ModelEvaluationEntry):
        if metric == "MAE":
            return entry.mae
        if metric == "MAPE (%)":
            return entry.mape
        return entry.rmse

    valid = [e for e in evaluated if _get_val(e) is not None]
    valid.sort(key=lambda e: float(_get_val(e)))  # type: ignore[arg-type]

    names = [e.model_name for e in valid]
    values = [float(_get_val(e)) for e in valid]  # type: ignore[arg-type]
    colors = [
        PALETTE["success"] if e.model_key == report.best_model_key else PALETTE["accent"]
        for e in valid
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                marker_color=colors,
                text=[f"{v:,.4f}" if metric != "MAPE (%)" else f"{v:,.2f}%" for v in values],
                textposition="outside",
                name=metric,
            )
        ]
    )
    fig.update_layout(
        title=f"Model Comparison by {metric} (Lower is Better • Green = Best)",
        template="plotly_white",
        height=380,
        margin=dict(l=45, r=24, t=56, b=50),
        xaxis=dict(title="Forecasting Model", automargin=True),
        yaxis=dict(title=metric, automargin=True),
    )
    return fig


def build_mae_rmse_training_time_chart(report: ModelComparisonReport) -> go.Figure:
    """Plot side-by-side MAE vs RMSE and Training Time for all evaluated models."""
    evaluated = [e for e in report.entries if e.status == "Evaluated"]
    names = [e.model_name for e in evaluated]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAE & RMSE Comparison", "Training Time (Seconds)"),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Bar(
            x=names,
            y=[e.mae for e in evaluated],
            name="MAE",
            marker_color=PALETTE["highlight"],
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=[e.rmse for e in evaluated],
            name="RMSE",
            marker_color=PALETTE["primary"],
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=[e.training_time_seconds for e in evaluated],
            name="Train Time (s)",
            marker_color=PALETTE["warning"],
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Error Metrics (MAE / RMSE) & Training Duration",
        template="plotly_white",
        barmode="group",
        height=380,
        margin=dict(l=45, r=24, t=64, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
    )
    fig.update_yaxes(title_text=f"Error ({report.target_column})", row=1, col=1)
    fig.update_yaxes(title_text="Seconds", row=1, col=2)
    return fig


def build_individual_actual_vs_predicted_chart(
    entry: ModelEvaluationEntry,
    target_column: str,
    is_best: bool = False,
) -> go.Figure:
    """Build an interactive Actual vs. Predicted Plotly line chart for one model."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=entry.test_timestamps,
            y=entry.y_test,
            mode="lines",
            name="Actual",
            line=dict(color="#0F172A", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=entry.test_timestamps,
            y=entry.y_pred,
            mode="lines",
            name="Predicted",
            line=dict(
                color=PALETTE["success"] if is_best else PALETTE["accent"],
                width=2.0,
                dash="dot" if entry.model_family == "statistical" else "solid",
            ),
        )
    )

    badge = " ★ Best Model" if is_best else ""
    mae_txt = f"{entry.mae:,.2f}" if entry.mae is not None else "N/A"
    rmse_txt = f"{entry.rmse:,.2f}" if entry.rmse is not None else "N/A"
    fig.update_layout(
        title=f"{entry.model_name}{badge} (MAE={mae_txt}, RMSE={rmse_txt})",
        template="plotly_white",
        height=310,
        margin=dict(l=40, r=20, t=52, b=36),
        xaxis_title="Test Timestamp",
        yaxis_title=target_column,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
