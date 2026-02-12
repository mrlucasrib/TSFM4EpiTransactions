from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze conformal intervals vs model probabilistic intervals from a single parquet."
        )
    )
    parser.add_argument("--data_path", required=True, help="Path to conformal parquet file")
    parser.add_argument(
        "--output_dir",
        default="artifacts_to_paper/analysis/conformal_vs_model",
        help="Directory to write plots and tables",
    )
    parser.add_argument(
        "--default_alpha",
        type=float,
        default=0.1,
        help="Fallback alpha if alpha_used is missing",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.01,
        help="Eta value for CWC penalty",
    )
    parser.add_argument(
        "--surge_method",
        choices=["p90_rolling", "mean_plus_2std"],
        default="p90_rolling",
        help="Method for defining surge threshold",
    )
    parser.add_argument(
        "--surge_window",
        type=int,
        default=52,
        help="Rolling window length for surge threshold",
    )
    parser.add_argument(
        "--surge_quantile",
        type=float,
        default=0.9,
        help="Quantile used for surge threshold",
    )
    parser.add_argument(
        "--peak_quantile",
        type=float,
        default=0.9,
        help="Quantile used for peak coverage",
    )
    parser.add_argument(
        "--volatility_method",
        choices=["abs_diff", "abs_residual"],
        default="abs_diff",
        help="Volatility proxy for conditional coverage bins",
    )
    parser.add_argument(
        "--volatility_bins",
        default=None,
        help="Comma-separated quantile edges, e.g. 0,0.2,0.4,0.6,0.8,1",
    )
    parser.add_argument(
        "--norm_method",
        choices=["iqr", "mean"],
        default="iqr",
        help="Normalization method for interval widths",
    )
    parser.add_argument(
        "--operational_threshold",
        type=float,
        default=None,
        help="Operational threshold for exceedance and alert metrics",
    )
    return parser.parse_args()


def _safe_item_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def _coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def _mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(upper - lower))


def _median_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.median(upper - lower))


def _width_percentile(lower: np.ndarray, upper: np.ndarray, q: float) -> float:
    return float(np.quantile(upper - lower, q))


def _cwc(mean_width: float, coverage: float, alpha: float, eta: float) -> float:
    target = 1.0 - alpha
    if coverage >= target:
        return mean_width
    penalty = np.exp(-eta * (coverage - target))
    return mean_width * (1.0 + penalty)


def _interval_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    width = upper - lower
    below = y_true < lower
    above = y_true > upper
    penalty = (2.0 / alpha) * ((lower - y_true) * below + (y_true - upper) * above)
    return float(np.mean(width + penalty))


def _normalized_scale(y_true: np.ndarray, method: str) -> float:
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


def _surge_mask(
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


def _peak_mask(y_true: np.ndarray, quantile: float) -> np.ndarray:
    threshold = np.quantile(y_true, quantile)
    return y_true > threshold


def _volatility_series(df: pd.DataFrame, method: str) -> np.ndarray:
    if method == "abs_residual":
        return (df["y_true"] - df["y_pred"]).abs().to_numpy()
    return df["y_true"].diff().abs().fillna(0.0).to_numpy()


def _parse_quantile_bins(value: Optional[str]) -> Optional[list[float]]:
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


def _quantile_bin_labels(edges: np.ndarray) -> list[str]:
    labels = []
    for start, end in zip(edges[:-1], edges[1:]):
        labels.append(f"{int(start * 100)}-{int(end * 100)}%")
    return labels


def _select_model_interval_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    if "predicted_p05" in df.columns and "predicted_p95" in df.columns:
        return "predicted_p05", "predicted_p95", 0.10
    if "predicted_p10" in df.columns and "predicted_p90" in df.columns:
        return "predicted_p10", "predicted_p90", 0.20
    return None, None, None


def _clean_df(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    return cleaned.dropna(subset=columns)


def _compute_metrics(
    df: pd.DataFrame,
    lower_col: str,
    upper_col: str,
    alpha: float,
    eta: float,
) -> dict:
    y_true = df["y_true"].to_numpy()
    lower = df[lower_col].to_numpy()
    upper = df[upper_col].to_numpy()
    coverage = _coverage(y_true, lower, upper)
    mean_width = _mean_width(lower, upper)
    median_width = _median_width(lower, upper)
    cwc = _cwc(mean_width, coverage, alpha, eta)
    return {
        "n": int(len(df)),
        "coverage": coverage,
        "mean_width": mean_width,
        "median_width": median_width,
        "cwc": cwc,
        "alpha": alpha,
        "coverage_target": 1.0 - alpha,
    }


def _subset_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    mask: np.ndarray,
) -> float:
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])))


def _plot_item(
    df: pd.DataFrame,
    item_id: str,
    output_path: Path,
    model_lower: Optional[str],
    model_upper: Optional[str],
) -> None:
    series = df.sort_values("datetime")

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(series["datetime"], series["y_true"], label="Actual", color="#2E86AB")
    ax.plot(series["datetime"], series["y_pred"], label="Prediction", color="#A23B72")

    if model_lower and model_upper:
        ax.fill_between(
            series["datetime"],
            series[model_lower],
            series[model_upper],
            color="#A23B72",
            alpha=0.2,
            label="Model interval",
        )

    ax.fill_between(
        series["datetime"],
        series["y_lower"],
        series["y_upper"],
        color="#1F7A8C",
        alpha=0.2,
        label="Conformal interval",
    )

    ax.set_title(f"Intervals comparison - {item_id}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_summary(metrics_df: pd.DataFrame, output_path: Path) -> None:
    metrics = ["coverage", "mean_width", "median_width", "cwc"]
    items = metrics_df["item_id"].unique()
    interval_types = ["model", "conformal"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        for offset, interval_type in enumerate(interval_types):
            subset = metrics_df[metrics_df["interval_type"] == interval_type]
            values = [
                subset[subset["item_id"] == item][metric].iloc[0]
                if not subset[subset["item_id"] == item].empty
                else np.nan
                for item in items
            ]
            positions = np.arange(len(items)) + (offset - 0.5) * 0.35
            ax.bar(positions, values, width=0.35, label=interval_type)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xticks(np.arange(len(items)))
        ax.set_xticklabels(items, rotation=45, ha="right")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_overall(metrics_overall: pd.DataFrame, output_path: Path) -> None:
    metrics = ["coverage", "mean_width", "median_width", "cwc"]
    interval_types = metrics_overall["interval_type"].tolist()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = metrics_overall[metric].tolist()
        ax.bar(interval_types, values, color=["#A23B72", "#1F7A8C"])
        ax.set_title(metric.replace("_", " ").title())
        ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_tradeoff(metrics_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    for interval_type in metrics_df["interval_type"].unique():
        subset = metrics_df[metrics_df["interval_type"] == interval_type]
        ax.scatter(
            subset["coverage"],
            subset["mean_width"],
            alpha=0.7,
            label=interval_type,
        )
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Mean width")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_regime_overall(metrics_overall: pd.DataFrame, output_path: Path) -> None:
    metrics = ["coverage_endemic", "coverage_surge", "coverage_peak"]
    if not all(metric in metrics_overall.columns for metric in metrics):
        return
    interval_types = metrics_overall["interval_type"].tolist()

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    bar_width = 0.25
    positions = np.arange(len(interval_types))
    for idx, metric in enumerate(metrics):
        values = metrics_overall[metric].tolist()
        ax.bar(positions + (idx - 1) * bar_width, values, width=bar_width, label=metric)
    ax.set_xticks(positions)
    ax.set_xticklabels(interval_types)
    ax.set_ylabel("Coverage")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_analysis(
    data_path: Path,
    output_dir: Path,
    default_alpha: float = 0.1,
    eta: float = 0.01,
    surge_method: str = "p90_rolling",
    surge_window: int = 52,
    surge_quantile: float = 0.9,
    peak_quantile: float = 0.9,
    volatility_method: str = "abs_diff",
    volatility_bins: Optional[list[float]] = None,
    norm_method: str = "iqr",
    operational_threshold: Optional[float] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(data_path)

    required_cols = {"item_id", "datetime", "y_true", "y_pred", "y_lower", "y_upper"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    model_lower, model_upper, model_alpha = _select_model_interval_columns(df)
    if model_lower is None or model_upper is None:
        logger.warning("Model interval columns not found (predicted_p05/p95 or p10/p90)")

    per_item_records = []
    volatility_records = []
    operational_records = []
    items_output_dir = output_dir / "plots" / "items"
    quantile_bins = volatility_bins
    if quantile_bins is None:
        quantile_bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    for item_id, group in df.groupby("item_id"):
        cleaned = _clean_df(group, ["y_true", "y_lower", "y_upper", "y_pred"])
        if cleaned.empty:
            continue
        cleaned = cleaned.sort_values("datetime")

        y_true_all = cleaned["y_true"].to_numpy()
        norm_scale = _normalized_scale(y_true_all, norm_method)
        surge_mask_all = _surge_mask(y_true_all, surge_method, surge_window, surge_quantile)
        endemic_mask_all = ~surge_mask_all
        peak_mask_all = _peak_mask(y_true_all, peak_quantile)
        volatility = _volatility_series(cleaned, volatility_method)

        edges = np.quantile(volatility, quantile_bins)
        edges = np.unique(edges)
        volatility_bins_series = None
        if len(edges) >= 2:
            labels = _quantile_bin_labels(np.array(quantile_bins))
            if len(labels) == len(edges) - 1:
                volatility_bins_series = pd.cut(volatility, bins=edges, include_lowest=True, labels=labels)
            else:
                volatility_bins_series = pd.cut(volatility, bins=edges, include_lowest=True)
        if volatility_bins_series is not None:
            volatility_bins_series = pd.Series(volatility_bins_series, index=cleaned.index)

        alpha_values = None
        if "alpha_used" in cleaned.columns:
            alpha_values = cleaned["alpha_used"].replace([np.inf, -np.inf], np.nan).dropna()
        alpha = float(alpha_values.median()) if alpha_values is not None and not alpha_values.empty else default_alpha

        def _add_interval_metrics(
            df_source: pd.DataFrame,
            lower_col: str,
            upper_col: str,
            label: str,
            alpha_value: float,
        ) -> None:
            lower = df_source[lower_col].to_numpy()
            upper = df_source[upper_col].to_numpy()
            y_true = df_source["y_true"].to_numpy()
            base_metrics = _compute_metrics(
                df_source,
                lower_col=lower_col,
                upper_col=upper_col,
                alpha=alpha_value,
                eta=eta,
            )
            width_p90 = _width_percentile(lower, upper, 0.9)
            interval_score = _interval_score(y_true, lower, upper, alpha_value)
            coverage_error = abs(base_metrics["coverage"] - (1.0 - alpha_value))
            lower_negative_rate = float(np.mean(lower < 0))
            miss_rate = float(np.mean(y_true > upper))
            indices = df_source.index.to_numpy()
            endemic_mask = endemic_mask_all[indices]
            surge_mask = surge_mask_all[indices]
            peak_mask = peak_mask_all[indices]
            metrics = {
                **base_metrics,
                "item_id": str(item_id),
                "interval_type": label,
                "coverage_error": coverage_error,
                "width_p90": width_p90,
                "norm_mean_width": base_metrics["mean_width"] / norm_scale,
                "norm_median_width": base_metrics["median_width"] / norm_scale,
                "norm_width_p90": width_p90 / norm_scale,
                "interval_score": interval_score,
                "coverage_endemic": _subset_coverage(y_true, lower, upper, endemic_mask),
                "coverage_surge": _subset_coverage(y_true, lower, upper, surge_mask),
                "coverage_peak": _subset_coverage(y_true, lower, upper, peak_mask),
                "lower_negative_rate": lower_negative_rate,
                "miss_rate": miss_rate,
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
                            "coverage": _subset_coverage(y_true, lower, upper, bin_mask.to_numpy()),
                        }
                    )

            if operational_threshold is not None:
                threshold = operational_threshold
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

        _add_interval_metrics(cleaned, "y_lower", "y_upper", "conformal", alpha)

        if model_lower and model_upper:
            model_clean = _clean_df(cleaned, ["y_true", model_lower, model_upper])
            if not model_clean.empty and model_alpha is not None:
                _add_interval_metrics(model_clean, model_lower, model_upper, "model", model_alpha)

        output_path = items_output_dir / f"{_safe_item_id(str(item_id))}.png"
        _plot_item(cleaned, str(item_id), output_path, model_lower, model_upper)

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
    per_item_df.to_csv(output_dir / "metrics_per_item.csv", index=False)

    if per_item_df.empty:
        logger.warning("No metrics computed; check input data and interval columns")
        return

    if volatility_records:
        volatility_df = pd.DataFrame(volatility_records)
        volatility_df.to_csv(output_dir / "metrics_volatility_bins.csv", index=False)

    if operational_records:
        operational_df = pd.DataFrame(operational_records)
        operational_df.to_csv(output_dir / "metrics_operational.csv", index=False)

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
    overall_df.to_csv(output_dir / "metrics_overall.csv", index=False)

    _plot_summary(per_item_df, output_dir / "plots" / "summary_metrics.png")
    _plot_tradeoff(per_item_df, output_dir / "plots" / "coverage_width_tradeoff.png")
    if not overall_df.empty:
        _plot_overall(overall_df, output_dir / "plots" / "overall_metrics.png")
        _plot_regime_overall(overall_df, output_dir / "plots" / "regime_coverage_overall.png")

    logger.info("Saved analysis outputs to %s", output_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    quantile_bins = _parse_quantile_bins(args.volatility_bins)
    run_analysis(
        data_path=Path(args.data_path),
        output_dir=Path(args.output_dir),
        default_alpha=args.default_alpha,
        eta=args.eta,
        surge_method=args.surge_method,
        surge_window=args.surge_window,
        surge_quantile=args.surge_quantile,
        peak_quantile=args.peak_quantile,
        volatility_method=args.volatility_method,
        volatility_bins=quantile_bins,
        norm_method=args.norm_method,
        operational_threshold=args.operational_threshold,
    )


if __name__ == "__main__":
    main()
