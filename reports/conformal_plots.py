from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def safe_item_id(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)


def plot_item(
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)


def plot_summary(metrics_df: pd.DataFrame, output_path: Path) -> None:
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)


def plot_overall(metrics_overall: pd.DataFrame, output_path: Path) -> None:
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)


def plot_tradeoff(metrics_df: pd.DataFrame, output_path: Path) -> None:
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)


def plot_regime_overall(metrics_overall: pd.DataFrame, output_path: Path) -> None:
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)
