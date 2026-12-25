"""
Reusable backend module for Exploratory Data Analysis (EDA) on preprocessed time series data.

All calculations run strictly on the filtered copy of the preprocessed dataset without
mutating stored DataFrames or generating synthetic/fake analytical outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf


@dataclass(frozen=True)
class TargetSummaryStats:
    """Descriptive statistics computed from actual target observations."""

    count: int
    mean: Optional[float]
    median: Optional[float]
    minimum: Optional[float]
    maximum: Optional[float]
    std_dev: Optional[float]
    min_timestamp: Optional[pd.Timestamp]
    max_timestamp: Optional[pd.Timestamp]
    iqr_outlier_count: int


@dataclass(frozen=True)
class TrendAnalysisResult:
    """Trend summary computed via linear regression and moving smoothing."""

    available: bool
    direction: str
    slope_per_step: Optional[float]
    percent_change: Optional[float]
    trend_series: Optional[pd.Series]
    reason: str = ""


@dataclass(frozen=True)
class SeasonalityAnalysisResult:
    """Seasonal decomposition and frequency-aware seasonality summary."""

    available: bool
    detected_frequency_label: str
    seasonal_period: Optional[int]
    observed: Optional[pd.Series] = None
    trend: Optional[pd.Series] = None
    seasonal: Optional[pd.Series] = None
    residual: Optional[pd.Series] = None
    seasonal_strength: Optional[float] = None
    grouped_profile: Optional[pd.DataFrame] = None
    grouped_profile_label: str = ""
    reason: str = ""


@dataclass(frozen=True)
class AutocorrelationResult:
    """ACF and PACF lag values with 95% significance bounds."""

    available: bool
    lags: List[int] = field(default_factory=list)
    acf_values: List[float] = field(default_factory=list)
    pacf_values: List[float] = field(default_factory=list)
    confidence_bound: Optional[float] = None
    strongest_lag: Optional[int] = None
    strongest_acf: Optional[float] = None
    reason: str = ""


@dataclass
class EDAReport:
    """Complete EDA analytical bundle for the selected time window."""

    filtered_df: pd.DataFrame
    date_column: str
    target_column: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    stats: TargetSummaryStats
    rolling_window: int
    rolling_mean: pd.Series
    rolling_std: pd.Series
    trend: TrendAnalysisResult
    seasonality: SeasonalityAnalysisResult
    autocorrelation: AutocorrelationResult
    correlation_matrix: Optional[pd.DataFrame]
    observations_summary: List[str]


def filter_dataframe_by_date_range(
    df: pd.DataFrame,
    date_column: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return a non-mutating copy filtered inclusively by calendar date boundaries."""
    working = df.copy()
    dt_series = pd.to_datetime(working[date_column])
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    mask = (dt_series >= start_ts) & (dt_series <= end_ts)
    return working.loc[mask].sort_values(by=date_column, kind="mergesort").reset_index(drop=True)


def compute_target_statistics(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
) -> TargetSummaryStats:
    """Compute descriptive statistics and IQR outlier count on actual target values."""
    valid_df = df[[date_column, target_column]].dropna(subset=[target_column])
    count = int(len(valid_df))
    if count == 0:
        return TargetSummaryStats(
            count=0,
            mean=None,
            median=None,
            minimum=None,
            maximum=None,
            std_dev=None,
            min_timestamp=None,
            max_timestamp=None,
            iqr_outlier_count=0,
        )

    series = valid_df[target_column].astype(float)
    min_pos = series.idxmin()
    max_pos = series.idxmax()

    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    outlier_count = int(((series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))).sum()) if count >= 4 else 0

    return TargetSummaryStats(
        count=count,
        mean=float(series.mean()),
        median=float(series.median()),
        minimum=float(series.min()),
        maximum=float(series.max()),
        std_dev=float(series.std(ddof=1)) if count > 1 else 0.0,
        min_timestamp=pd.Timestamp(valid_df.loc[min_pos, date_column]),
        max_timestamp=pd.Timestamp(valid_df.loc[max_pos, date_column]),
        iqr_outlier_count=outlier_count,
    )


def analyze_trend(
    df: pd.DataFrame,
    target_column: str,
) -> TrendAnalysisResult:
    """Estimate linear trend direction and magnitude from actual observations."""
    series = df[target_column].dropna().astype(float)
    if len(series) < 3:
        return TrendAnalysisResult(
            available=False,
            direction="Insufficient Data",
            slope_per_step=None,
            percent_change=None,
            trend_series=None,
            reason="At least 3 non-null observations are required to analyze trend.",
        )

    x = np.arange(len(series), dtype=float)
    y = series.to_numpy(dtype=float)

    if np.allclose(y, y[0]):
        fitted = pd.Series(y, index=series.index)
        return TrendAnalysisResult(
            available=True,
            direction="Flat",
            slope_per_step=0.0,
            percent_change=0.0,
            trend_series=fitted,
        )

    slope, intercept = np.polyfit(x, y, 1)
    fitted_vals = slope * x + intercept
    fitted_series = pd.Series(fitted_vals, index=series.index)

    std_y = float(np.std(y))
    normalized_change = abs(slope * (len(series) - 1)) / std_y if std_y > 0 else 0.0
    if normalized_change < 0.15:
        direction = "Stable / Weak Trend"
    elif slope > 0:
        direction = "Upward"
    else:
        direction = "Downward"

    start_fit = fitted_vals[0]
    end_fit = fitted_vals[-1]
    pct_change = ((end_fit - start_fit) / abs(start_fit) * 100.0) if start_fit != 0 else None

    return TrendAnalysisResult(
        available=True,
        direction=direction,
        slope_per_step=float(slope),
        percent_change=float(pct_change) if pct_change is not None else None,
        trend_series=fitted_series,
    )


def _infer_frequency_and_period(dt_series: pd.Series) -> Tuple[str, Optional[int], str]:
    """
    Determine dominant timestamp cadence and appropriate seasonal period without assuming daily data.

    Returns (frequency_label, seasonal_period, profile_granularity).
    """
    clean_dt = pd.Series(dt_series).dropna().sort_values(kind="mergesort")
    if len(clean_dt) < 4:
        return "Insufficient timestamps", None, ""

    deltas = clean_dt.diff().dropna()
    positive_deltas = deltas[deltas > pd.Timedelta(0)]
    if positive_deltas.empty:
        return "Zero-interval timestamps", None, ""

    median_sec = float(positive_deltas.median().total_seconds())

    # Sub-hourly (~1-30 min)
    if 45 <= median_sec <= 1900:
        steps_per_day = max(2, int(round(86400 / median_sec)))
        if steps_per_day <= 96:
            return f"Sub-hourly (~{int(round(median_sec / 60))} min)", steps_per_day, "Hour of Day"
        return f"High-frequency (~{int(round(median_sec))}s)", None, "Hour of Day"

    # Hourly (~1 hour)
    if 2700 <= median_sec <= 5400:
        return "Hourly (~1 hr)", 24, "Hour of Day"

    # Daily (~1 day)
    if 75600 <= median_sec <= 97200:
        return "Daily (~1 day)", 7, "Day of Week"

    # Weekly (~7 days)
    if 518400 <= median_sec <= 691200:
        return "Weekly (~7 days)", 52, "Month"

    # Monthly (~28-31 days)
    if 2332800 <= median_sec <= 2764800:
        return "Monthly (~1 month)", 12, "Month"

    # Quarterly (~90 days)
    if 7516800 <= median_sec <= 8208000:
        return "Quarterly (~3 months)", 4, "Quarter"

    return f"Custom / Irregular (~{median_sec / 86400:.2f} days)", None, ""


def _build_seasonal_profile(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
    granularity: str,
) -> Optional[pd.DataFrame]:
    """Aggregate actual target means across calendar cycles when meaningful."""
    if not granularity or len(df) < 4:
        return None

    dt = pd.to_datetime(df[date_column])
    vals = df[target_column]
    temp = pd.DataFrame({"dt": dt, "val": vals}).dropna(subset=["val"])
    if temp.empty:
        return None

    if granularity == "Hour of Day":
        temp["Bucket"] = temp["dt"].dt.hour
        grouped = temp.groupby("Bucket", as_index=False)["val"].mean().sort_values("Bucket")
        grouped["Bucket"] = grouped["Bucket"].map(lambda h: f"{int(h):02d}:00")
    elif granularity == "Day of Week":
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        temp["DayIdx"] = temp["dt"].dt.day_of_week
        grouped = temp.groupby("DayIdx", as_index=False)["val"].mean().sort_values("DayIdx")
        grouped["Bucket"] = grouped["DayIdx"].map(lambda i: day_names[int(i)])
        grouped = grouped[["Bucket", "val"]]
    elif granularity == "Month":
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        temp["MonthIdx"] = temp["dt"].dt.month
        grouped = temp.groupby("MonthIdx", as_index=False)["val"].mean().sort_values("MonthIdx")
        grouped["Bucket"] = grouped["MonthIdx"].map(lambda m: month_names[int(m) - 1])
        grouped = grouped[["Bucket", "val"]]
    elif granularity == "Quarter":
        temp["QIdx"] = temp["dt"].dt.quarter
        grouped = temp.groupby("QIdx", as_index=False)["val"].mean().sort_values("QIdx")
        grouped["Bucket"] = grouped["QIdx"].map(lambda q: f"Q{int(q)}")
        grouped = grouped[["Bucket", "val"]]
    else:
        return None

    if len(grouped) < 2:
        return None
    return grouped.rename(columns={"val": f"Average {target_column}"})


def analyze_seasonality(
    df: pd.DataFrame,
    date_column: str,
    target_column: str,
) -> SeasonalityAnalysisResult:
    """Run seasonal decomposition when frequency and observation count support it."""
    freq_label, period, profile_granularity = _infer_frequency_and_period(df[date_column])
    profile_df = _build_seasonal_profile(df, date_column, target_column, profile_granularity)

    clean = df[[date_column, target_column]].dropna(subset=[target_column]).copy()
    if period is None or period < 2:
        return SeasonalityAnalysisResult(
            available=False,
            detected_frequency_label=freq_label,
            seasonal_period=None,
            grouped_profile=profile_df,
            grouped_profile_label=profile_granularity,
            reason=(
                f"Detected cadence '{freq_label}' does not map to a standard fixed seasonal period "
                "for classical decomposition."
            ),
        )

    min_required = 2 * period
    if len(clean) < min_required:
        return SeasonalityAnalysisResult(
            available=False,
            detected_frequency_label=freq_label,
            seasonal_period=period,
            grouped_profile=profile_df,
            grouped_profile_label=profile_granularity,
            reason=(
                f"Insufficient observations for '{freq_label}' seasonality: need at least "
                f"{min_required} non-null observations (2 full cycles of period {period}), "
                f"but filtered window has {len(clean)}."
            ),
        )

    # Check if there are duplicate timestamps or NaN gaps that would break decomposition
    if clean[date_column].duplicated().any():
        return SeasonalityAnalysisResult(
            available=False,
            detected_frequency_label=freq_label,
            seasonal_period=period,
            grouped_profile=profile_df,
            grouped_profile_label=profile_granularity,
            reason=(
                "Filtered dataset contains duplicate timestamps. Aggregate or deduplicate timestamps "
                "in Data Preprocessing to run seasonal decomposition."
            ),
        )

    series = pd.Series(
        clean[target_column].to_numpy(dtype=float),
        index=pd.DatetimeIndex(clean[date_column]),
    )

    try:
        decomp = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="period")
    except Exception as exc:
        return SeasonalityAnalysisResult(
            available=False,
            detected_frequency_label=freq_label,
            seasonal_period=period,
            grouped_profile=profile_df,
            grouped_profile_label=profile_granularity,
            reason=f"Seasonal decomposition could not be computed: {exc}",
        )

    resid_var = float(np.nanvar(decomp.resid))
    seas_plus_resid_var = float(np.nanvar(decomp.seasonal + decomp.resid))
    strength = (
        max(0.0, 1.0 - (resid_var / seas_plus_resid_var))
        if seas_plus_resid_var > 0
        else 0.0
    )

    return SeasonalityAnalysisResult(
        available=True,
        detected_frequency_label=freq_label,
        seasonal_period=period,
        observed=decomp.observed,
        trend=decomp.trend,
        seasonal=decomp.seasonal,
        residual=decomp.resid,
        seasonal_strength=float(strength),
        grouped_profile=profile_df,
        grouped_profile_label=profile_granularity,
    )


def analyze_autocorrelation(
    df: pd.DataFrame,
    target_column: str,
    requested_max_lags: int = 30,
) -> AutocorrelationResult:
    """Compute ACF and PACF up to a safe lag bound for the available observations."""
    series = df[target_column].dropna().astype(float)
    n = len(series)
    if n < 10:
        return AutocorrelationResult(
            available=False,
            reason=f"At least 10 non-null observations are needed for autocorrelation analysis (found {n}).",
        )

    if float(series.std(ddof=1)) == 0.0:
        return AutocorrelationResult(
            available=False,
            reason="Target series has zero variance (constant values); autocorrelation is undefined.",
        )

    max_acf_lags = min(requested_max_lags, n - 2)
    max_pacf_lags = min(requested_max_lags, max(1, (n // 2) - 1))
    nlags = max(1, min(max_acf_lags, max_pacf_lags))

    acf_vals = acf(series.to_numpy(), nlags=nlags, fft=True)
    try:
        pacf_vals = pacf(series.to_numpy(), nlags=nlags, method="ywm")
    except Exception:
        pacf_vals = np.full(nlags + 1, np.nan)

    lags = list(range(len(acf_vals)))
    conf = 1.96 / np.sqrt(n)

    strongest_lag: Optional[int] = None
    strongest_acf: Optional[float] = None
    if nlags >= 1:
        non_zero_acf = acf_vals[1:]
        idx_max = int(np.argmax(np.abs(non_zero_acf)))
        strongest_lag = idx_max + 1
        strongest_acf = float(non_zero_acf[idx_max])

    return AutocorrelationResult(
        available=True,
        lags=lags,
        acf_values=[float(v) for v in acf_vals],
        pacf_values=[float(v) if not np.isnan(v) else 0.0 for v in pacf_vals],
        confidence_bound=float(conf),
        strongest_lag=strongest_lag,
        strongest_acf=strongest_acf,
    )


def compute_numeric_correlation(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Compute Pearson correlation matrix across non-boolean numeric columns when >= 2 exist."""
    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
    ]
    # Exclude columns with zero variance or < 2 valid pairs
    valid_cols = [
        col
        for col in numeric_cols
        if df[col].dropna().nunique() > 1
    ]
    if len(valid_cols) < 2:
        return None
    return df[valid_cols].corr(method="pearson")


def build_written_observations(
    date_column: str,
    target_column: str,
    stats: TargetSummaryStats,
    rolling_std: pd.Series,
    trend: TrendAnalysisResult,
    seasonality: SeasonalityAnalysisResult,
    autocorr: AutocorrelationResult,
    corr_matrix: Optional[pd.DataFrame],
) -> List[str]:
    """Generate an honest written summary strictly from calculated EDA metrics."""
    observations: List[str] = []

    if stats.count == 0:
        return ["No non-null target observations are available in the selected date window."]

    observations.append(
        f"**Sample Coverage & Cadence:** Analyzed **{stats.count:,}** observations of "
        f"`{target_column}` with detected frequency **{seasonality.detected_frequency_label}**."
    )

    if stats.mean is not None and stats.median is not None and stats.std_dev is not None:
        observations.append(
            f"**Central Tendency & Spread:** Mean is **{stats.mean:,.2f}** (median **{stats.median:,.2f}**, "
            f"std. dev. **{stats.std_dev:,.2f}**). Values range from **{stats.minimum:,.2f}** "
            f"(on `{stats.min_timestamp}`) to **{stats.maximum:,.2f}** (on `{stats.max_timestamp}`)."
        )

    if trend.available and trend.slope_per_step is not None:
        pct_text = (
            f" ({trend.percent_change:+.1f}% across the fitted span)"
            if trend.percent_change is not None
            else ""
        )
        observations.append(
            f"**Trend Pattern:** Overall linear trend is **{trend.direction}** "
            f"with an average slope of **{trend.slope_per_step:+.4f}** per step{pct_text}."
        )
    else:
        observations.append(f"**Trend Pattern:** {trend.reason}")

    if seasonality.available and seasonality.seasonal_strength is not None:
        strength_pct = seasonality.seasonal_strength * 100.0
        strength_label = (
            "strong" if strength_pct >= 50 else ("moderate" if strength_pct >= 20 else "mild")
        )
        msg = (
            f"**Seasonality:** Detected **{strength_label}** periodic seasonality "
            f"(period = **{seasonality.seasonal_period}**, seasonal strength = **{strength_pct:.1f}%**)."
        )
        if seasonality.grouped_profile is not None and len(seasonality.grouped_profile) >= 2:
            val_col = seasonality.grouped_profile.columns[1]
            peak_row = seasonality.grouped_profile.loc[seasonality.grouped_profile[val_col].idxmax()]
            low_row = seasonality.grouped_profile.loc[seasonality.grouped_profile[val_col].idxmin()]
            msg += (
                f" Highest average occurs at **{peak_row['Bucket']}** ({peak_row[val_col]:,.2f}) "
                f"and lowest at **{low_row['Bucket']}** ({low_row[val_col]:,.2f})."
            )
        observations.append(msg)
    else:
        observations.append(f"**Seasonality:** {seasonality.reason}")

    valid_rstd = rolling_std.dropna()
    if not valid_rstd.empty and stats.iqr_outlier_count >= 0:
        observations.append(
            f"**Fluctuations & Outliers:** Rolling standard deviation ranges between "
            f"**{valid_rstd.min():,.2f}** and **{valid_rstd.max():,.2f}**, with "
            f"**{stats.iqr_outlier_count:,}** IQR-flagged outlier(s) in the selected window."
        )

    if autocorr.available and autocorr.strongest_lag is not None and autocorr.strongest_acf is not None:
        observations.append(
            f"**Autocorrelation:** Strongest non-zero lag correlation is at **Lag {autocorr.strongest_lag}** "
            f"(ACF = **{autocorr.strongest_acf:+.3f}**; 95% significance bound ±{autocorr.confidence_bound:.3f})."
        )
    else:
        observations.append(f"**Autocorrelation:** {autocorr.reason}")

    if corr_matrix is not None and target_column in corr_matrix.columns:
        others = corr_matrix[target_column].drop(labels=[target_column], errors="ignore").dropna()
        if not others.empty:
            top_col = others.abs().idxmax()
            top_val = float(others.loc[top_col])
            observations.append(
                f"**Numeric Feature Correlation:** `{target_column}` correlates most strongly with "
                f"`{top_col}` (Pearson r = **{top_val:+.3f}**)."
            )

    return observations


def run_eda_analysis(
    preprocessed_df: pd.DataFrame,
    date_column: str,
    target_column: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    rolling_window: int = 7,
    max_lags: int = 30,
) -> EDAReport:
    """Run the full EDA computation pipeline on the filtered preprocessed dataset."""
    if preprocessed_df is None or preprocessed_df.empty:
        raise ValueError("Preprocessed dataset is empty.")

    filtered = filter_dataframe_by_date_range(
        preprocessed_df,
        date_column=date_column,
        start_date=start_date,
        end_date=end_date,
    )

    stats = compute_target_statistics(filtered, date_column=date_column, target_column=target_column)

    safe_window = max(2, min(rolling_window, max(2, len(filtered))))
    target_float = filtered[target_column].astype(float) if not filtered.empty else pd.Series(dtype=float)
    rolling_mean = target_float.rolling(window=safe_window, min_periods=1).mean()
    rolling_std = target_float.rolling(window=safe_window, min_periods=2).std()

    trend = analyze_trend(filtered, target_column=target_column)
    seasonality = analyze_seasonality(filtered, date_column=date_column, target_column=target_column)
    autocorr = analyze_autocorrelation(filtered, target_column=target_column, requested_max_lags=max_lags)
    corr_matrix = compute_numeric_correlation(filtered)

    summary_lines = build_written_observations(
        date_column=date_column,
        target_column=target_column,
        stats=stats,
        rolling_std=rolling_std,
        trend=trend,
        seasonality=seasonality,
        autocorr=autocorr,
        corr_matrix=corr_matrix,
    )

    return EDAReport(
        filtered_df=filtered,
        date_column=date_column,
        target_column=target_column,
        start_date=pd.Timestamp(start_date),
        end_date=pd.Timestamp(end_date),
        stats=stats,
        rolling_window=safe_window,
        rolling_mean=rolling_mean,
        rolling_std=rolling_std,
        trend=trend,
        seasonality=seasonality,
        autocorrelation=autocorr,
        correlation_matrix=corr_matrix,
        observations_summary=summary_lines,
    )
