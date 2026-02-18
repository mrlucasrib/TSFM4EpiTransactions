from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from conformal_metrics import (  # noqa: E402
    MetricsConfig,
    compute_metrics,
    load_parquet,
    parse_quantile_bins,
    select_representative_item,
)
from conformal_narrative import generate_narrative  # noqa: E402
from conformal_plots import plot_item, plot_overall, plot_regime_overall, plot_summary, plot_tradeoff, safe_item_id  # noqa: E402

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create conformal interval reports from parquet inputs")
    parser.add_argument("--data_path", required=True, help="Parquet file or directory of parquet files")
    parser.add_argument(
        "--output_dir",
        default="reports/outputs/conformal",
        help="Directory to write plots, tables, and narrative",
    )
    parser.add_argument("--default_alpha", type=float, default=0.1, help="Fallback alpha if alpha_used missing")
    parser.add_argument("--eta", type=float, default=0.01, help="Eta value for CWC penalty")
    parser.add_argument(
        "--surge_method",
        choices=["p90_rolling", "mean_plus_2std"],
        default="p90_rolling",
        help="Method for defining surge threshold",
    )
    parser.add_argument("--surge_window", type=int, default=52, help="Rolling window length for surge threshold")
    parser.add_argument("--surge_quantile", type=float, default=0.9, help="Quantile used for surge threshold")
    parser.add_argument("--peak_quantile", type=float, default=0.9, help="Quantile used for peak coverage")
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
    parser.add_argument(
        "--plot_items",
        action="store_true",
        help="Plot all item-level series (can be slow for many items)",
    )
    parser.add_argument(
        "--max_item_plots",
        type=int,
        default=30,
        help="Maximum number of item plots when --plot_items is enabled",
    )
    parser.add_argument(
        "--write_parquet",
        action="store_true",
        help="Write metrics tables in parquet format in addition to CSV",
    )
    return parser.parse_args()


def _iter_parquet_paths(data_path: Path) -> Iterable[Path]:
    if data_path.is_file():
        return [data_path]
    return sorted(data_path.glob("*.parquet"))


def _write_table(df: pd.DataFrame, output_path: Path, write_parquet: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    if write_parquet:
        parquet_path = output_path.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)


def _plot_representative(
    df: pd.DataFrame,
    item_id: str,
    output_dir: Path,
    model_lower: str | None,
    model_upper: str | None,
) -> None:
    subset = df[df["item_id"] == item_id]
    if subset.empty:
        return
    output_path = output_dir / "plots" / f"representative_{safe_item_id(item_id)}.pdf"
    plot_item(subset, item_id, output_path, model_lower, model_upper)


def analyze_file(data_path: Path, output_dir: Path, config: MetricsConfig, write_parquet: bool, plot_items: bool, max_item_plots: int) -> None:
    df = load_parquet(str(data_path))
    per_item_df, overall_df, volatility_df, operational_df, model_spec = compute_metrics(df, config)

    _write_table(per_item_df, output_dir / "metrics_per_item.csv", write_parquet)
    if not overall_df.empty:
        _write_table(overall_df, output_dir / "metrics_overall.csv", write_parquet)
    if volatility_df is not None and not volatility_df.empty:
        _write_table(volatility_df, output_dir / "metrics_volatility_bins.csv", write_parquet)
    if operational_df is not None and not operational_df.empty:
        _write_table(operational_df, output_dir / "metrics_operational.csv", write_parquet)

    plots_dir = output_dir / "plots"
    if not per_item_df.empty:
        plot_summary(per_item_df, plots_dir / "summary_metrics.pdf")
        plot_tradeoff(per_item_df, plots_dir / "coverage_width_tradeoff.pdf")
    if not overall_df.empty:
        plot_overall(overall_df, plots_dir / "overall_metrics.pdf")
        plot_regime_overall(overall_df, plots_dir / "regime_coverage_overall.pdf")

    representative_item = select_representative_item(per_item_df, "conformal")
    if representative_item:
        _plot_representative(df, representative_item, output_dir, model_spec.lower, model_spec.upper)

    if plot_items:
        item_ids = df["item_id"].unique().tolist()
        if max_item_plots is not None:
            item_ids = item_ids[:max_item_plots]
        for item_id in item_ids:
            subset = df[df["item_id"] == item_id]
            output_path = plots_dir / "items" / f"{safe_item_id(str(item_id))}.pdf"
            plot_item(subset, str(item_id), output_path, model_spec.lower, model_spec.upper)

    generate_narrative(
        metrics_overall=overall_df,
        per_item_df=per_item_df,
        model_spec=model_spec,
        output_path=output_dir / "report.md",
        file_label=data_path.name,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    quantile_bins = parse_quantile_bins(args.volatility_bins)

    config = MetricsConfig(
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

    data_path = Path(args.data_path)
    output_root = Path(args.output_dir)
    input_paths = _iter_parquet_paths(data_path)
    if not input_paths:
        raise ValueError(f"No parquet files found in {data_path}")

    for path in input_paths:
        report_dir = output_root / path.stem
        logger.info("Analyzing %s -> %s", path, report_dir)
        analyze_file(
            data_path=path,
            output_dir=report_dir,
            config=config,
            write_parquet=args.write_parquet,
            plot_items=args.plot_items,
            max_item_plots=args.max_item_plots,
        )


if __name__ == "__main__":
    main()
