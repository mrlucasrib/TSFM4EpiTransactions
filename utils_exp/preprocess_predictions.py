"""Preprocess predictions parquet into per-series numpy arrays."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pickle

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "model_name",
    "item_id",
    "context_length",
    "prediction_length",
    "actual_value",
    "predicted_mean",
}


def _ensure_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _quantile_columns(df: pd.DataFrame) -> List[str]:
    pattern = re.compile(r"^predicted_p(\d+)$")
    matches = []
    for col in df.columns:
        match = pattern.match(col)
        if match:
            matches.append((int(match.group(1)), col))
    matches.sort(key=lambda pair: pair[0])
    return [col for _, col in matches]


def _apply_filters(
    df: pd.DataFrame,
    model_name: Optional[str],
    experiment_name: Optional[str],
    item_id: Optional[str],
    context_length: Optional[int],
    prediction_length: Optional[int],
) -> pd.DataFrame:
    filtered = df
    if model_name is not None:
        filtered = filtered[filtered["model_name"] == model_name]
    if experiment_name is not None and "experiment_name" in filtered.columns:
        filtered = filtered[filtered["experiment_name"] == experiment_name]
    if item_id is not None:
        filtered = filtered[filtered["item_id"] == item_id]
    if context_length is not None:
        filtered = filtered[filtered["context_length"] == context_length]
    if prediction_length is not None:
        filtered = filtered[filtered["prediction_length"] == prediction_length]
    return filtered


def _sort_predictions(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = []
    if "window_index" in df.columns:
        sort_cols.append("window_index")
    if "horizon_step" in df.columns:
        sort_cols.append("horizon_step")
    if "forecast_start" in df.columns:
        df = df.copy()
        df["_forecast_start_dt"] = pd.to_datetime(df["forecast_start"], errors="coerce")
        sort_cols.append("_forecast_start_dt")
    if not sort_cols:
        return df
    df = df.sort_values(sort_cols, kind="mergesort")
    if "_forecast_start_dt" in df.columns:
        df = df.drop(columns=["_forecast_start_dt"])
    return df


def build_series_arrays(
    df: pd.DataFrame,
    model_name: Optional[str] = None,
    experiment_name: Optional[str] = None,
    item_id: Optional[str] = None,
    context_length: Optional[int] = None,
    prediction_length: Optional[int] = None,
) -> Tuple[Dict[Tuple[str, str, int, int], np.ndarray], List[str]]:
    """
    Build per-series arrays keyed by (model_name, item_id, context_length, prediction_length).
    """
    df = _apply_filters(
        df,
        model_name=model_name,
        experiment_name=experiment_name,
        item_id=item_id,
        context_length=context_length,
        prediction_length=prediction_length,
    )
    if df.empty:
        return {}, []

    quantile_cols = _quantile_columns(df)
    column_order = ["actual_value", "predicted_mean"] + quantile_cols

    group_cols = ["model_name", "item_id", "context_length", "prediction_length"]
    series_dict: Dict[Tuple[str, str, int, int], np.ndarray] = {}

    for keys, group in df.groupby(group_cols):
        group_sorted = _sort_predictions(group)
        forecast_start = group_sorted["forecast_start"].iloc[0] if "forecast_start" in group_sorted.columns else None
        new_keys = keys + (forecast_start,) if forecast_start is not None else keys
        array = group_sorted[column_order].to_numpy()
        series_dict[new_keys] = array
    return series_dict, column_order


def _serialize_pickle(
    series_dict: Dict[Tuple[str, str, int, int], np.ndarray],
    column_order: List[str],
    output_path: Path,
) -> None:
    payload = {
        "columns": column_order,
        "series": series_dict,
    }
    with output_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def preprocess_predictions(
    data_path: Path,
    output_path: Path,
    model_name: Optional[str] = None,
    experiment_name: Optional[str] = None,
    item_id: Optional[str] = None,
    context_length: Optional[int] = None,
    prediction_length: Optional[int] = None,
) -> None:
    df = pd.read_parquet(data_path)
    _ensure_columns(df, REQUIRED_COLUMNS)

    series_dict, column_order = build_series_arrays(
        df,
        model_name=model_name,
        experiment_name=experiment_name,
        item_id=item_id,
        context_length=context_length,
        prediction_length=prediction_length,
    )

    if not series_dict:
        raise ValueError("No series found for the provided filters")

    _serialize_pickle(series_dict, column_order, output_path)
    logger.info("Saved %s series to %s", len(series_dict), output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess predictions parquet into per-series numpy arrays",
    )
    parser.add_argument("--data_path", required=True, help="Path to predictions.parquet")
    parser.add_argument("--output_path", required=True, help="Path to output .pkl")
    parser.add_argument("--model_name", default=None, help="Filter by model_name")
    parser.add_argument("--experiment_name", default=None, help="Filter by experiment_name")
    parser.add_argument("--item_id", default=None, help="Filter by item_id")
    parser.add_argument("--context_length", type=int, default=None, help="Filter by context_length")
    parser.add_argument(
        "--prediction_length",
        type=int,
        default=None,
        help="Filter by prediction_length",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    preprocess_predictions(
        data_path=Path(args.data_path),
        output_path=Path(args.output_path),
        model_name=args.model_name,
        experiment_name=args.experiment_name,
        item_id=args.item_id,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
    )


if __name__ == "__main__":
    main()
