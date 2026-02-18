from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "item_id",
    "datetime",
    "y_true",
    "y_pred",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute MASE/CRPS and ranks from conformal parquets")
    parser.add_argument("--data_path", required=True, help="Parquet file or directory of parquet files")
    parser.add_argument(
        "--output_dir",
        default="reports/outputs/probabilistic",
        help="Directory to write plots, tables, and autorank outputs",
    )
    parser.add_argument("--seasonality", type=int, default=12, help="Seasonality for MASE scale")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for Friedman test in autorank",
    )
    parser.add_argument(
        "--skip_autorank",
        action="store_true",
        help="Skip autorank analysis and CD diagram",
    )
    return parser.parse_args()


def _iter_parquet_paths(data_path: Path) -> list[Path]:
    if data_path.is_file():
        return [data_path]
    return sorted(data_path.glob("*.parquet"))


def _parse_filename_metadata(path: Path) -> tuple[str, str, Optional[int], Optional[int]]:
    name = path.stem
    match = re.match(
        r"^(?P<experiment>[^_]+)_(?P<model>.+)_ctx(?P<context>\d+)_pred(?P<pred>\d+)_conformal$",
        name,
    )
    if not match:
        return name, "unknown", None, None
    experiment = match.group("experiment")
    model = match.group("model")
    context = int(match.group("context"))
    pred = int(match.group("pred"))
    return experiment, model, context, pred


def _quantile_columns(df: pd.DataFrame) -> list[tuple[str, float]]:
    quantiles = []
    for col in df.columns:
        if col.startswith("predicted_p"):
            level = col.replace("predicted_p", "")
            if level.isdigit():
                quantiles.append((col, float(level) / 100.0))
    quantiles = sorted(quantiles, key=lambda x: x[1])
    return quantiles


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def _crps_from_quantiles(y_true: np.ndarray, quantile_preds: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """
    Compute CRPS from quantile predictions using GluonTS formula.
    QL(tau) = (tau - 1{y < q_tau}) * (y - q_tau)
    CRPS = mean(QL across all quantiles)
    
    Reference: GluonTS quantile loss definition
    """
    if not quantile_preds:
        return np.full_like(y_true, np.nan, dtype=float)
    
    losses = []
    for q, preds in quantile_preds:
        # QL(q) = (q - 1{y < q_hat}) * (y - q_hat)
        indicator = (y_true < preds).astype(float)
        loss = (q - indicator) * (y_true - preds)
        losses.append(loss)
    
    losses = np.array(losses)  # shape: (n_quantiles, n_samples)
    crps = np.mean(losses, axis=0)  # Average across quantiles
    return crps


def _mase_scale(series: np.ndarray, seasonality: int) -> float:
    if len(series) <= seasonality:
        return float("nan")
    diffs = np.abs(series[seasonality:] - series[:-seasonality])
    scale = float(np.mean(diffs))
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    return scale


def _ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def _plot_bar(data: pd.DataFrame, value_col: str, label_col: str, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(data[label_col], data[value_col], color="#2E86AB")
    ax.set_title(title)
    ax.set_ylabel(value_col)
    ax.set_xticks(range(len(data[label_col])))
    ax.set_xticklabels(data[label_col], rotation=45, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", format="pdf")
    plt.close(fig)


def compute_metrics(df: pd.DataFrame, seasonality: int) -> pd.DataFrame:
    quantile_cols = _quantile_columns(df)
    if not quantile_cols:
        raise ValueError("No quantile columns found (expected predicted_p10..predicted_p90)")

    quantile_arrays = [(q, df[col].to_numpy()) for col, q in quantile_cols]
    df = df.copy()
    df["crps"] = _crps_from_quantiles(df["y_true"].to_numpy(), quantile_arrays)

    group_cols = [
        "experiment_name",
        "model_name",
        "item_id",
        "context_length",
        "prediction_length",
    ]
    results = []
    for keys, group in df.groupby(group_cols):
        experiment_name, model_name, item_id, context_length, prediction_length = keys
        group = group.sort_values("datetime")
        series = group.groupby("datetime")["y_true"].median().to_numpy()
        scale = _mase_scale(series, seasonality)
        errors = np.abs(group["y_true"].to_numpy() - group["y_pred"].to_numpy())
        mase = float(np.mean(errors) / scale) if np.isfinite(scale) else float("nan")
        results.append(
            {
                "experiment_name": experiment_name,
                "model_name": model_name,
                "item_id": item_id,
                "context_length": int(context_length),
                "prediction_length": int(prediction_length),
                "n": int(len(group)),
                "MASE": mase,
                "CRPS": float(np.nanmean(group["crps"].to_numpy())),
            }
        )

    return pd.DataFrame(results)


def summarize_tables(metrics_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    disease_mase = (
        metrics_df.groupby("experiment_name")
        .apply(lambda g: np.average(g["MASE"], weights=g["n"]), include_groups=False)
        .reset_index(name="MASE")
        .sort_values("MASE")
    )

    disease_crps = (
        metrics_df.groupby("experiment_name")
        .apply(lambda g: np.average(g["CRPS"], weights=g["n"]), include_groups=False)
        .reset_index(name="CRPS")
        .sort_values("CRPS")
    )

    disease_model_mase = (
        metrics_df.groupby(["experiment_name", "model_name"])
        .apply(lambda g: np.average(g["MASE"], weights=g["n"]), include_groups=False)
        .reset_index(name="MASE")
        .sort_values(["experiment_name", "MASE"])
    )

    disease_model_crps = (
        metrics_df.groupby(["experiment_name", "model_name"])
        .apply(lambda g: np.average(g["CRPS"], weights=g["n"]), include_groups=False)
        .reset_index(name="CRPS")
        .sort_values(["experiment_name", "CRPS"])
    )

    model_ctx_pred_crps = (
        metrics_df.groupby(["model_name", "context_length", "prediction_length"])
        .apply(lambda g: np.average(g["CRPS"], weights=g["n"]), include_groups=False)
        .reset_index(name="CRPS")
        .sort_values(["model_name", "context_length", "prediction_length"])
    )

    return {
        "mase_by_disease": disease_mase,
        "crps_by_disease": disease_crps,
        "mase_by_disease_model": disease_model_mase,
        "crps_by_disease_model": disease_model_crps,
        "crps_by_model_ctx_pred": model_ctx_pred_crps,
    }


def _best_by_disease_table(
    disease_model_mase: pd.DataFrame,
    disease_model_crps: pd.DataFrame,
) -> pd.DataFrame:
    best_mase = (
        disease_model_mase.sort_values(["experiment_name", "MASE"]).groupby("experiment_name").first()
    )
    best_crps = (
        disease_model_crps.sort_values(["experiment_name", "CRPS"]).groupby("experiment_name").first()
    )

    rows = []
    for experiment_name in sorted(set(best_mase.index) | set(best_crps.index)):
        mase_row = best_mase.loc[experiment_name] if experiment_name in best_mase.index else None
        crps_row = best_crps.loc[experiment_name] if experiment_name in best_crps.index else None
        rows.append(
            {
                "experiment_name": experiment_name,
                "MASE": float(mase_row["MASE"]) if mase_row is not None else float("nan"),
                "MASE_model": str(mase_row["model_name"]) if mase_row is not None else "",
                "CRPS": float(crps_row["CRPS"]) if crps_row is not None else float("nan"),
                "CRPS_model": str(crps_row["model_name"]) if crps_row is not None else "",
            }
        )

    return pd.DataFrame(rows)


def _write_latex_best_table(df: pd.DataFrame, output_path: Path) -> None:
    latex_df = df.copy()
    latex_df["MASE"] = latex_df["MASE"].map(lambda v: "" if not np.isfinite(v) else f"\\textbf{{{v:.4f}}}")
    latex_df["CRPS"] = latex_df["CRPS"].map(lambda v: "" if not np.isfinite(v) else f"\\textbf{{{v:.4f}}}")
    latex_df = latex_df[["experiment_name", "MASE", "MASE_model", "CRPS", "CRPS_model"]]
    latex = latex_df.to_latex(index=False, escape=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex)


def _model_label(model_name: str) -> str:
    mapping = {
        "auto_arima": "AutoArima",
        "auto_ets": "AutoETS",
        "auto_theta": "AutoTheta",
        "chronos-t5-base": "ChronosT5Base",
        "lagllama": "LagLlama",
        "moirai-base": "MoiraiBase",
        "moirai-moe-base": "MoiraiMoeBase",
        "timesfm-1.0": "TimesFM",
        "tinytimemixer-r1": "TinyTimeMixer",
    }
    return mapping.get(model_name, model_name)


def _format_ranked_row(values: list[float]) -> list[str]:
    valid = [(idx, val) for idx, val in enumerate(values) if np.isfinite(val)]
    if not valid:
        return ["" for _ in values]
    sorted_vals = sorted(valid, key=lambda x: x[1])
    best_idx = sorted_vals[0][0]
    second_idx = sorted_vals[1][0] if len(sorted_vals) > 1 else None
    formatted = []
    for idx, val in enumerate(values):
        if not np.isfinite(val):
            formatted.append("")
            continue
        if idx == best_idx:
            formatted.append(f"\\bfseries {val:.4f}")
        elif second_idx is not None and idx == second_idx:
            formatted.append(f"\\itshape {val:.4f}")
        else:
            formatted.append(f"{val:.4f}")
    return formatted


def _write_metric_table(
    metric_name: str,
    table_df: pd.DataFrame,
    output_path: Path,
    caption: str,
    label: str,
) -> None:
    if table_df.empty:
        return

    models = [_model_label(name) for name in table_df.columns]
    column_spec = "l" + "S" * len(models)

    lines = []
    lines.append("\\begin{table*}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\resizebox{\\linewidth}{!}{")
    lines.append(f"\\begin{{tabular}}{{{column_spec}}}")
    lines.append("\\toprule")
    header_models = " & ".join(["{Model}"] + [f"{{{model}}}" for model in models])
    header_disease = " & ".join(["{Disease}"] + ["{}"] * len(models))
    lines.append(header_models + " \\")
    lines.append(header_disease + " \\")
    lines.append("\\midrule")

    for disease, row in table_df.iterrows():
        values = [row[col] for col in table_df.columns]
        formatted = _format_ranked_row(values)
        line = " & ".join([str(disease)] + formatted)
        lines.append(line + " \\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("}")
    lines.append("\\end{table*}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def _pivot_metric_table(
    disease_model_df: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    pivot = disease_model_df.pivot(index="experiment_name", columns="model_name", values=metric)
    ordered_cols = sorted(pivot.columns, key=lambda name: _model_label(name))
    return pivot[ordered_cols]


def run_autorank(metrics_df: pd.DataFrame, output_dir: Path, alpha: float) -> None:
    try:
        from autorank import autorank, create_report, plot_stats
    except ImportError as exc:
        raise ImportError("autorank is required. Install with: pip install autorank") from exc

    pivot = (
        metrics_df.groupby(["experiment_name", "model_name"])
        .apply(lambda g: np.average(g["CRPS"], weights=g["n"]), include_groups=False)
        .reset_index(name="CRPS")
        .pivot(index="experiment_name", columns="model_name", values="CRPS")
    )
    pivot = pivot.dropna(axis=1, how="any")
    if pivot.shape[1] < 2:
        logger.warning("Skipping autorank: need at least two models with complete data")
        return

    result = autorank(pivot, alpha=alpha, verbose=False)
    report_text = create_report(result)
    if report_text is None:
        report_text = "Autorank report was empty; see rank table and CD diagram for details."
    (output_dir / "autorank_report.txt").write_text(report_text)

    rank_df = getattr(result, "rankdf", None)
    if rank_df is not None:
        rank_df.to_csv(output_dir / "autorank_ranks.csv", index=False)

    fig = plot_stats(result)
    if hasattr(fig, "savefig"):
        fig.savefig(output_dir / "autorank_cd_diagram.pdf", bbox_inches="tight")
    else:
        import matplotlib.pyplot as plt

        plt.savefig(output_dir / "autorank_cd_diagram.pdf", bbox_inches="tight")
        plt.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()

    data_path = Path(args.data_path)
    input_paths = _iter_parquet_paths(data_path)
    if not input_paths:
        raise ValueError(f"No parquet files found in {data_path}")

    output_dir = Path(args.output_dir)
    _ensure_output_dir(output_dir)

    all_metrics = []
    for path in input_paths:
        df = pd.read_parquet(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {path.name}: {sorted(missing)}")
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.dropna(subset=["datetime"])

        experiment, model, context, pred = _parse_filename_metadata(path)
        df["experiment_name"] = experiment
        df["model_name"] = model
        df["context_length"] = context if context is not None else -1
        df["prediction_length"] = pred if pred is not None else -1

        metrics_df = compute_metrics(df, seasonality=args.seasonality)
        metrics_df["source_file"] = path.name
        all_metrics.append(metrics_df)

    if not all_metrics:
        raise ValueError("No metrics computed from inputs")

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_path = output_dir / "metrics_by_item.csv"
    _write_table(metrics_df, metrics_path)

    tables = summarize_tables(metrics_df)
    _write_table(tables["mase_by_disease"], output_dir / "mase_by_disease.csv")
    _write_table(tables["crps_by_disease"], output_dir / "crps_by_disease.csv")
    _write_table(tables["mase_by_disease_model"], output_dir / "mase_by_disease_model.csv")
    _write_table(tables["crps_by_disease_model"], output_dir / "crps_by_disease_model.csv")
    _write_table(tables["crps_by_model_ctx_pred"], output_dir / "crps_by_model_ctx_pred.csv")

    best_by_disease = _best_by_disease_table(
        tables["mase_by_disease_model"],
        tables["crps_by_disease_model"],
    )
    _write_table(best_by_disease, output_dir / "best_by_disease.csv")
    _write_latex_best_table(best_by_disease, output_dir / "best_by_disease.tex")

    mase_pivot = _pivot_metric_table(tables["mase_by_disease_model"], metric="MASE")
    crps_pivot = _pivot_metric_table(tables["crps_by_disease_model"], metric="CRPS")
    _write_metric_table(
        metric_name="MASE",
        table_df=mase_pivot,
        output_path=output_dir / "mase_by_disease_table.tex",
        caption="MASE metric by disease.",
        label="tab:disease_models_mase",
    )
    _write_metric_table(
        metric_name="CRPS",
        table_df=crps_pivot,
        output_path=output_dir / "crps_by_disease_table.tex",
        caption="CRPS metric by disease.",
        label="tab:disease_models_crps",
    )

    _plot_bar(
        tables["mase_by_disease"],
        value_col="MASE",
        label_col="experiment_name",
        output_path=output_dir / "plots" / "mase_by_disease.pdf",
        title="MASE by Disease",
    )
    _plot_bar(
        tables["crps_by_disease"],
        value_col="CRPS",
        label_col="experiment_name",
        output_path=output_dir / "plots" / "crps_by_disease.pdf",
        title="CRPS by Disease",
    )

    if not args.skip_autorank:
        run_autorank(metrics_df, output_dir, alpha=args.alpha)


if __name__ == "__main__":
    main()
