from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"item_id", "datetime", "y_true", "y_pred", "y_lower", "y_upper"}


@dataclass(frozen=True)
class MetricsConfig:
    default_alpha: float = 0.1
    eta: float = 0.01
    surge_method: str = "p90_rolling"
    surge_window: int = 52
    surge_quantile: float = 0.9
    peak_quantile: float = 0.9
    volatility_method: str = "abs_diff"
    volatility_bins: Optional[list[float]] = None
    norm_method: str = "iqr"
    operational_threshold: Optional[float] = None


@dataclass(frozen=True)
class IntervalSpec:
    lower: Optional[str]
    upper: Optional[str]
    alpha: Optional[float]


def load_parquet(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df.dropna(subset=["datetime"])


def select_model_interval_columns(df: pd.DataFrame) -> IntervalSpec:
    if "predicted_p05" in df.columns and "predicted_p95" in df.columns:
        return IntervalSpec("predicted_p05", "predicted_p95", 0.10)
    if "predicted_p10" in df.columns and "predicted_p90" in df.columns:
        return IntervalSpec("predicted_p10", "predicted_p90", 0.20)
    return IntervalSpec(None, None, None)


def clean_df(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    return cleaned.dropna(subset=columns)


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(upper - lower))


def median_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.median(upper - lower))


def width_percentile(lower: np.ndarray, upper: np.ndarray, q: float) -> float:
    return float(np.quantile(upper - lower, q))


def cwc(mean_width_value: float, coverage_value: float, alpha: float, eta: float) -> float:
    target = 1.0 - alpha
    if coverage_value >= target:
        return mean_width_value
    penalty = np.exp(-eta * (coverage_value - target))
    return mean_width_value * (1.0 + penalty)


def interval_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    width = upper - lower
    below = y_true < lower
    above = y_true > upper
    penalty = (2.0 / alpha) * ((lower - y_true) * below + (y_true - upper) * above)
    return float(np.mean(width + penalty))


def normalized_scale(y_true: np.ndarray, method: str) -> float:
    if method == "iqr":
        q75, q25 = np.quantile(y_true, [0.75, 0.25])
        scale = q75 - q25
    else:
        scale = float(np.mean(y_true))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.mean(y_true))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return float(scale)


def surge_mask(
    y_true: np.ndarray,
    method: str,
    window: int,
    quantile: float,
) -> np.ndarray:
    series = pd.Series(y_true)
    if method == "mean_plus_2std":
        base = series.shift(1).rolling(window=window, min_periods=max(3, window // 3)).mean()
        spread = series.shift(1).rolling(window=window, min_periods=max(3, window // 3)).std()
        threshold = base + 2.0 * spread
        fallback = series.mean() + 2.0 * series.std()
    else:
        threshold = series.shift(1).rolling(window=window, min_periods=max(3, window // 3)).quantile(quantile)
        fallback = series.quantile(quantile)
    threshold = threshold.fillna(fallback)
    return series > threshold


def peak_mask(y_true: np.ndarray, quantile: float) -> np.ndarray:
    threshold = np.quantile(y_true, quantile)
    return y_true > threshold


def volatility_series(df: pd.DataFrame, method: str) -> np.ndarray:
    if method == "abs_residual":
        return (df["y_true"] - df["y_pred"]).abs().to_numpy()
    return df["y_true"].diff().abs().fillna(0.0).to_numpy()


def parse_quantile_bins(value: Optional[str]) -> Optional[list[float]]:
    if not value:
        return None
    parts = [float(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) < 2:
        return None
    parts = sorted(set(parts))
    if parts[0] < 0 or parts[-1] > 1:
        raise ValueError("volatility_bins must be within [0, 1]")
    if parts[0] != 0.0:
        parts = [0.0] + parts
    if parts[-1] != 1.0:
        parts = parts + [1.0]
    return parts


def quantile_bin_labels(edges: np.ndarray) -> list[str]:
    labels = []
    for start, end in zip(edges[:-1], edges[1:]):
        labels.append(f"{int(start * 100)}-{int(end * 100)}%")
    return labels


def subset_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
) -> float:
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])))


def select_representative_item(per_item_df: pd.DataFrame, interval_type: str) -> Optional[str]:
    subset = per_item_df[per_item_df["interval_type"] == interval_type]
    if subset.empty:
        return None
    coverage_error_median = float(np.median(subset["coverage_error"]))
    mean_width_median = float(np.median(subset["mean_width"]))
    scores = (
        (subset["coverage_error"] - coverage_error_median).abs()
        + (subset["mean_width"] - mean_width_median).abs()
    )
    best_idx = scores.idxmin()
    return str(subset.loc[best_idx, "item_id"])


def compute_metrics(
    df: pd.DataFrame,
    config: MetricsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], IntervalSpec]:
    model_spec = select_model_interval_columns(df)

    per_item_records = []
    volatility_records = []
    operational_records = []
    quantile_bins = config.volatility_bins or [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for item_id, group in df.groupby("item_id"):
        cleaned = clean_df(group, ["y_true", "y_lower", "y_upper", "y_pred"])
        if cleaned.empty:
            continue
        cleaned = cleaned.sort_values("datetime")

        y_true_all = cleaned["y_true"].to_numpy()
        norm_scale = normalized_scale(y_true_all, config.norm_method)
        surge_mask_all = surge_mask(y_true_all, config.surge_method, config.surge_window, config.surge_quantile)
        surge_mask_series = pd.Series(surge_mask_all, index=cleaned.index).fillna(False).astype(bool)
        endemic_mask_series = (~surge_mask_series).astype(bool)
        peak_mask_series = (
            pd.Series(peak_mask(y_true_all, config.peak_quantile), index=cleaned.index)
            .fillna(False)
            .astype(bool)
        )
        volatility = volatility_series(cleaned, config.volatility_method)

        edges = np.quantile(volatility, quantile_bins)
        edges = np.unique(edges)
        volatility_bins_series = None
        if len(edges) >= 2:
            labels = quantile_bin_labels(np.array(quantile_bins))
            if len(labels) == len(edges) - 1:
                volatility_bins_series = pd.cut(volatility, bins=edges, include_lowest=True, labels=labels)
            else:
                volatility_bins_series = pd.cut(volatility, bins=edges, include_lowest=True)
        if volatility_bins_series is not None:
            volatility_bins_series = pd.Series(volatility_bins_series, index=cleaned.index)

        alpha_values = None
        if "alpha_used" in cleaned.columns:
            alpha_values = cleaned["alpha_used"].replace([np.inf, -np.inf], np.nan).dropna()
        alpha = float(alpha_values.median()) if alpha_values is not None and not alpha_values.empty else config.default_alpha

        def add_interval_metrics(
            df_source: pd.DataFrame,
            lower_col: str,
            upper_col: str,
            label: str,
            alpha_value: float,
        ) -> None:
            lower = df_source[lower_col].to_numpy()
            upper = df_source[upper_col].to_numpy()
            y_true = df_source["y_true"].to_numpy()
            base_coverage = coverage(y_true, lower, upper)
            base_mean_width = mean_width(lower, upper)
            base_median_width = median_width(lower, upper)
            width_p90 = width_percentile(lower, upper, 0.9)
            interval_score_value = interval_score(y_true, lower, upper, alpha_value)
            coverage_error = abs(base_coverage - (1.0 - alpha_value))
            lower_negative_rate = float(np.mean(lower < 0))
            miss_rate = float(np.mean(y_true > upper))
            endemic_mask = endemic_mask_series.loc[df_source.index].to_numpy()
            surge_mask_local = surge_mask_series.loc[df_source.index].to_numpy()
            peak_mask_local = peak_mask_series.loc[df_source.index].to_numpy()
            metrics = {
                "item_id": str(item_id),
                "interval_type": label,
                "n": int(len(df_source)),
                "coverage": base_coverage,
                "coverage_error": coverage_error,
                "coverage_endemic": subset_coverage(y_true, lower, upper, endemic_mask),
                "coverage_surge": subset_coverage(y_true, lower, upper, surge_mask_local),
                "coverage_peak": subset_coverage(y_true, lower, upper, peak_mask_local),
                "mean_width": base_mean_width,
                "median_width": base_median_width,
                "width_p90": width_p90,
                "norm_mean_width": base_mean_width / norm_scale,
                "norm_median_width": base_median_width / norm_scale,
                "norm_width_p90": width_p90 / norm_scale,
                "interval_score": interval_score_value,
                "cwc": cwc(base_mean_width, base_coverage, alpha_value, config.eta),
                "lower_negative_rate": lower_negative_rate,
                "miss_rate": miss_rate,
                "alpha": alpha_value,
                "coverage_target": 1.0 - alpha_value,
            }
            per_item_records.append(metrics)

            if volatility_bins_series is not None:
                bins_for_source = volatility_bins_series.loc[df_source.index]
                for bin_label in bins_for_source.dropna().unique():
                    bin_mask = bins_for_source == bin_label
                    volatility_records.append(
                        {
                            "item_id": str(item_id),
                            "interval_type": label,
                            "bin": str(bin_label),
                            "n": int(bin_mask.sum()),
                            "coverage": subset_coverage(y_true, lower, upper, bin_mask.to_numpy()),
                        }
                    )

            if config.operational_threshold is not None:
                threshold = config.operational_threshold
                exceed_rate = float(np.mean(y_true > threshold))
                alert_rate = float(np.mean(upper > threshold))
                alarm_rate = float(np.mean((upper > threshold) & (y_true <= threshold)))
                cross_idx = np.where(y_true > threshold)[0]
                alert_idx = np.where(upper > threshold)[0]
                lead_time = float("nan")
                if cross_idx.size > 0:
                    first_cross = int(cross_idx[0])
                    prior_alerts = alert_idx[alert_idx <= first_cross]
                    if prior_alerts.size > 0:
                        lead_time = float(first_cross - int(prior_alerts[0]))
                operational_records.append(
                    {
                        "item_id": str(item_id),
                        "interval_type": label,
                        "exceed_rate": exceed_rate,
                        "alert_rate": alert_rate,
                        "alarm_rate": alarm_rate,
                        "miss_rate": miss_rate,
                        "lead_time": lead_time,
                    }
                )

        add_interval_metrics(cleaned, "y_lower", "y_upper", "conformal", alpha)

        if model_spec.lower and model_spec.upper and model_spec.alpha is not None:
            model_clean = clean_df(cleaned, ["y_true", model_spec.lower, model_spec.upper])
            if not model_clean.empty:
                add_interval_metrics(model_clean, model_spec.lower, model_spec.upper, "model", model_spec.alpha)

    per_item_columns = [
        "item_id",
        "interval_type",
        "n",
        "coverage",
        "coverage_error",
        "coverage_endemic",
        "coverage_surge",
        "coverage_peak",
        "mean_width",
        "median_width",
        "width_p90",
        "norm_mean_width",
        "norm_median_width",
        "norm_width_p90",
        "interval_score",
        "cwc",
        "lower_negative_rate",
        "miss_rate",
        "alpha",
        "coverage_target",
    ]
    per_item_df = pd.DataFrame(per_item_records, columns=per_item_columns)
    per_item_df.sort_values(["item_id", "interval_type"], inplace=True)

    volatility_df = pd.DataFrame(volatility_records) if volatility_records else None
    operational_df = pd.DataFrame(operational_records) if operational_records else None

    overall_records = []
    for interval_type in ["conformal", "model"]:
        subset = per_item_df[per_item_df["interval_type"] == interval_type]
        if subset.empty:
            continue
        overall = {
            "interval_type": interval_type,
            "n": int(subset["n"].sum()),
            "coverage": float(np.average(subset["coverage"], weights=subset["n"])),
            "coverage_error": float(np.average(subset["coverage_error"], weights=subset["n"])),
            "coverage_endemic": float(np.average(subset["coverage_endemic"], weights=subset["n"])),
            "coverage_surge": float(np.average(subset["coverage_surge"], weights=subset["n"])),
            "coverage_peak": float(np.average(subset["coverage_peak"], weights=subset["n"])),
            "mean_width": float(np.average(subset["mean_width"], weights=subset["n"])),
            "median_width": float(np.average(subset["median_width"], weights=subset["n"])),
            "width_p90": float(np.average(subset["width_p90"], weights=subset["n"])),
            "norm_mean_width": float(np.average(subset["norm_mean_width"], weights=subset["n"])),
            "norm_median_width": float(np.average(subset["norm_median_width"], weights=subset["n"])),
            "norm_width_p90": float(np.average(subset["norm_width_p90"], weights=subset["n"])),
            "interval_score": float(np.average(subset["interval_score"], weights=subset["n"])),
            "cwc": float(np.average(subset["cwc"], weights=subset["n"])),
            "lower_negative_rate": float(np.average(subset["lower_negative_rate"], weights=subset["n"])),
            "miss_rate": float(np.average(subset["miss_rate"], weights=subset["n"])),
            "alpha": float(np.average(subset["alpha"], weights=subset["n"])),
            "coverage_target": float(np.average(subset["coverage_target"], weights=subset["n"])),
        }
        overall_records.append(overall)

    overall_df = pd.DataFrame(overall_records)

    return per_item_df, overall_df, volatility_df, operational_df, model_spec
