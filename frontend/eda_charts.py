"""
Interactive Plotly and diagnostic Matplotlib chart builders for the EDA dashboard.
"""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backend.eda import EDAReport
from frontend.styles import PALETTE


def build_historical_line_chart(report: EDAReport, show_trend: bool = True) -> go.Figure:
    """Build an interactive Plotly historical time-series chart with optional linear trend."""
    df = report.filtered_df
    date_col = report.date_column
    target_col = report.target_column

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df[date_col],
            y=df[target_col],
            mode="lines",
            name=target_col,
            line=dict(color=PALETTE["accent"], width=2),
        )
    )

    if show_trend and report.trend.available and report.trend.trend_series is not None:
        valid_mask = df[target_col].notna()
        fig.add_trace(
            go.Scatter(
                x=df.loc[valid_mask, date_col],
                y=report.trend.trend_series,
                mode="lines",
                name=f"Linear Trend ({report.trend.direction})",
                line=dict(color="#DC2626", width=2, dash="dash"),
            )
        )

    fig.update_layout(
        title=f"Historical Time Series: {target_col}",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=24, t=54, b=40),
        xaxis_title=date_col,
        yaxis_title=target_col,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
    )
    return fig


def build_distribution_histogram(report: EDAReport) -> go.Figure:
    """Build an interactive Plotly histogram showing target distribution and mean/median."""
    series = report.filtered_df[report.target_column].dropna()
    fig = go.Figure(
        data=[
            go.Histogram(
                x=series,
                nbinsx=min(40, max(8, int(len(series) ** 0.5))),
                marker_color=PALETTE["accent"],
                opacity=0.82,
                name="Distribution",
            )
        ]
    )

    if report.stats.mean is not None:
        fig.add_vline(
            x=report.stats.mean,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Mean: {report.stats.mean:,.2f}",
            annotation_position="top right",
        )
    if report.stats.median is not None:
        fig.add_vline(
            x=report.stats.median,
            line_dash="dot",
            line_color=PALETTE["success"],
            annotation_text=f"Median: {report.stats.median:,.2f}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=f"Distribution of {report.target_column}",
        template="plotly_white",
        height=360,
        margin=dict(l=40, r=24, t=54, b=40),
        xaxis_title=report.target_column,
        yaxis_title="Frequency",
        bargap=0.05,
    )
    return fig


def build_outlier_boxplot(report: EDAReport) -> go.Figure:
    """Build an interactive Plotly box plot highlighting spread and IQR outliers."""
    series = report.filtered_df[report.target_column].dropna()
    fig = go.Figure(
        data=[
            go.Box(
                y=series,
                name=report.target_column,
                boxpoints="outliers",
                marker_color=PALETTE["highlight"],
                line_color=PALETTE["primary"],
                boxmean=True,
            )
        ]
    )
    fig.update_layout(
        title=f"Outlier Box Plot: {report.target_column}",
        template="plotly_white",
        height=360,
        margin=dict(l=40, r=24, t=54, b=40),
        yaxis_title=report.target_column,
    )
    return fig


def build_rolling_stats_chart(report: EDAReport) -> go.Figure:
    """Build an interactive Plotly chart with rolling mean and rolling standard deviation."""
    df = report.filtered_df
    dates = df[report.date_column]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(
            f"Actual vs. {report.rolling_window}-Step Rolling Mean",
            f"{report.rolling_window}-Step Rolling Standard Deviation",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df[report.target_column],
            mode="lines",
            name="Actual",
            line=dict(color="#94A3B8", width=1.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=report.rolling_mean,
            mode="lines",
            name=f"Rolling Mean ({report.rolling_window})",
            line=dict(color=PALETTE["accent"], width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=report.rolling_std,
            mode="lines",
            name=f"Rolling Std ({report.rolling_window})",
            line=dict(color=PALETTE["warning"], width=2),
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"Rolling Mean & Volatility ({report.target_column})",
        template="plotly_white",
        height=470,
        margin=dict(l=40, r=24, t=64, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text=report.target_column, row=1, col=1)
    fig.update_yaxes(title_text="Std. Dev.", row=2, col=1)
    fig.update_xaxes(title_text=report.date_column, row=2, col=1)
    return fig


def build_decomposition_chart(report: EDAReport) -> go.Figure:
    """Build an interactive 4-panel Plotly seasonal decomposition chart."""
    seas = report.seasonality
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"),
    )

    components = [
        (seas.observed, "Observed", PALETTE["primary"], 1),
        (seas.trend, "Trend", PALETTE["accent"], 2),
        (seas.seasonal, "Seasonal", PALETTE["success"], 3),
        (seas.residual, "Residual", PALETTE["warning"], 4),
    ]
    for series, name, color, row_idx in components:
        if series is not None:
            fig.add_trace(
                go.Scatter(
                    x=series.index,
                    y=series.values,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=1.8),
                ),
                row=row_idx,
                col=1,
            )

    fig.update_layout(
        title=f"Seasonal Decomposition (Period = {seas.seasonal_period} • {seas.detected_frequency_label})",
        template="plotly_white",
        height=620,
        margin=dict(l=45, r=24, t=60, b=40),
        showlegend=False,
        hovermode="x unified",
    )
    return fig


def build_seasonal_profile_chart(report: EDAReport) -> go.Figure:
    """Build an interactive bar chart of average target values across calendar buckets."""
    profile_df = report.seasonality.grouped_profile
    val_col = profile_df.columns[1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=profile_df["Bucket"],
                y=profile_df[val_col],
                marker_color=PALETTE["highlight"],
                name=val_col,
            )
        ]
    )
    fig.update_layout(
        title=f"Average {report.target_column} by {report.seasonality.grouped_profile_label}",
        template="plotly_white",
        height=340,
        margin=dict(l=40, r=24, t=52, b=40),
        xaxis_title=report.seasonality.grouped_profile_label,
        yaxis_title=val_col,
    )
    return fig


def build_autocorrelation_chart(report: EDAReport) -> go.Figure:
    """Build interactive ACF and PACF Plotly stem/bar charts with 95% confidence bounds."""
    ac = report.autocorrelation
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Autocorrelation Function (ACF)",
            "Partial Autocorrelation Function (PACF)",
        ),
        horizontal_spacing=0.1,
    )

    fig.add_trace(
        go.Bar(
            x=ac.lags,
            y=ac.acf_values,
            marker_color=PALETTE["accent"],
            name="ACF",
            width=0.45,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=ac.lags,
            y=ac.pacf_values,
            marker_color=PALETTE["primary"],
            name="PACF",
            width=0.45,
        ),
        row=1,
        col=2,
    )

    if ac.confidence_bound is not None:
        for col_idx in (1, 2):
            fig.add_hline(
                y=ac.confidence_bound,
                line_dash="dash",
                line_color="#DC2626",
                row=1,
                col=col_idx,
            )
            fig.add_hline(
                y=-ac.confidence_bound,
                line_dash="dash",
                line_color="#DC2626",
                row=1,
                col=col_idx,
            )

    fig.update_layout(
        title=f"Autocorrelation Analysis: {report.target_column}",
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=24, t=60, b=40),
        showlegend=False,
    )
    fig.update_xaxes(title_text="Lag", row=1, col=1)
    fig.update_xaxes(title_text="Lag", row=1, col=2)
    fig.update_yaxes(title_text="Correlation", range=[-1.05, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Partial Correlation", range=[-1.05, 1.05], row=1, col=2)
    return fig


def build_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Build an interactive Plotly Pearson correlation heatmap for numeric variables."""
    labels = list(corr_matrix.columns)
    z_vals = corr_matrix.to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=z_vals,
            texttemplate="%{text:.2f}",
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title="Numerical Feature Correlation Heatmap (Pearson)",
        template="plotly_white",
        height=400,
        margin=dict(l=60, r=24, t=54, b=60),
    )
    return fig


def build_matplotlib_diagnostic_figure(report: EDAReport) -> matplotlib.figure.Figure:
    """Build a compact Matplotlib diagnostic summary (rolling band + distribution)."""
    df = report.filtered_df
    dates = pd.to_datetime(df[report.date_column])
    values = df[report.target_column].astype(float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), dpi=110)

    ax1.plot(dates, values, color="#94A3B8", linewidth=1.0, label="Actual")
    ax1.plot(dates, report.rolling_mean, color="#2563EB", linewidth=1.7, label=f"Rolling Mean ({report.rolling_window})")
    upper = report.rolling_mean + report.rolling_std.fillna(0.0)
    lower = report.rolling_mean - report.rolling_std.fillna(0.0)
    ax1.fill_between(dates, lower, upper, color="#93C5FD", alpha=0.3, label="±1 Rolling Std")
    ax1.set_title(f"{report.target_column} Rolling Envelope", fontsize=10, fontweight="bold")
    ax1.set_xlabel(report.date_column, fontsize=8.5)
    ax1.set_ylabel(report.target_column, fontsize=8.5)
    ax1.tick_params(axis="x", rotation=25, labelsize=8)
    ax1.tick_params(axis="y", labelsize=8)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8, loc="best")

    valid_vals = values.dropna()
    bins = min(30, max(6, int(len(valid_vals) ** 0.5))) if len(valid_vals) > 0 else 6
    ax2.hist(valid_vals, bins=bins, color="#2563EB", alpha=0.75, edgecolor="#FFFFFF")
    if report.stats.mean is not None:
        ax2.axvline(report.stats.mean, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Mean ({report.stats.mean:,.2f})")
    if report.stats.median is not None:
        ax2.axvline(report.stats.median, color="#059669", linestyle=":", linewidth=1.6, label=f"Median ({report.stats.median:,.2f})")
    ax2.set_title(f"{report.target_column} Value Distribution", fontsize=10, fontweight="bold")
    ax2.set_xlabel(report.target_column, fontsize=8.5)
    ax2.set_ylabel("Count", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="best")

    fig.tight_layout()
    return fig
