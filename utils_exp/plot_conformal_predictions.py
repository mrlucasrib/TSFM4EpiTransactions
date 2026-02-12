from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def _select_item(df: pd.DataFrame, item_id: Optional[str]) -> pd.DataFrame:
    if item_id is not None:
        filtered = df[df["item_id"] == item_id]
        if filtered.empty:
            raise ValueError(f"item_id '{item_id}' not found in data")
        return filtered
    unique_items = df["item_id"].unique()
    if len(unique_items) == 0:
        raise ValueError("No item_id values found in data")
    if len(unique_items) > 1:
        logger.warning("Multiple item_id values found, using first: %s", unique_items[0])
    return df[df["item_id"] == unique_items[0]]


def _infer_quantile_cols(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    lower_col = None
    upper_col = None
    for col in df.columns:
        if col == "predicted_p10":
            lower_col = col
        if col == "predicted_p90":
            upper_col = col
    return lower_col, upper_col


def plot_conformal_predictions(
    data_path: Path,
    item_id: Optional[str] = None,
    output_path: Optional[Path] = None,
    figsize: tuple[int, int] = (14, 8),
) -> None:
    df = pd.read_parquet(data_path)
    if "datetime" not in df.columns:
        raise ValueError("Missing 'datetime' column in parquet")
    if "y_pred" not in df.columns or "y_lower" not in df.columns or "y_upper" not in df.columns:
        raise ValueError("Missing conformal columns (y_pred/y_lower/y_upper)")

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    series = _select_item(df, item_id)
    series = series.sort_values("datetime")

    p10_col, p90_col = _infer_quantile_cols(series)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    axes[0].plot(series["datetime"], series["y_true"], label="Actual", color="#2E86AB")
    axes[0].plot(series["datetime"], series["y_pred"], label="Model mean", color="#A23B72")
    if p10_col and p90_col:
        axes[0].fill_between(
            series["datetime"],
            series[p10_col],
            series[p90_col],
            color="#A23B72",
            alpha=0.2,
            label="Model p10-p90",
        )
    axes[0].set_title("Model prediction")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(series["datetime"], series["y_true"], label="Actual", color="#2E86AB")
    axes[1].plot(series["datetime"], series["y_pred"], label="Conformal mean", color="#A23B72")
    axes[1].fill_between(
        series["datetime"],
        series["y_lower"],
        series["y_upper"],
        color="#1F7A8C",
        alpha=0.2,
        label="Conformal interval",
    )
    axes[1].set_title("Adaptive conformal prediction")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    else:
        plt.show()

    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot conformal predictions parquet")
    parser.add_argument("--data_path", required=True, help="Path to conformal parquet file")
    parser.add_argument("--item_id", default=None, help="Item id to plot")
    parser.add_argument("--output_path", default=None, help="Path to save plot image")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    output_path = Path(args.output_path) if args.output_path else None
    plot_conformal_predictions(
        data_path=Path(args.data_path),
        item_id=args.item_id,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
