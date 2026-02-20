from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from autorank import autorank, plot_stats, create_report

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"item_id", "datetime", "y_true", "y_pred"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overall analysis: compute per-item metrics and aggregate by model/context/prediction"
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="Directory of conformal parquet files",
    )
    parser.add_argument(
        "--output_dir",
        default="reports/outputs/overall",
        help="Directory to write tables and analysis",
    )
    parser.add_argument(
        "--seasonality",
        type=int,
        default=12,
        help="Seasonality for MASE scale",
    )
    parser.add_argument(
        "--cache_file",
        default="reports/outputs/overall/per_item_metrics_cache.parquet",
        help="Path to save/load cached per-item metrics",
    )
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Load cached per-item metrics instead of recomputing",
    )
    parser.add_argument(
        "--include_models",
        type=str,
        default=None,
        help="Comma-separated list of models to include (if set, only these models are analyzed)",
    )
    parser.add_argument(
        "--exclude_models",
        type=str,
        default=None,
        help="Comma-separated list of models to exclude from analysis",
    )
    return parser.parse_args()


def _iter_parquet_paths(data_path: Path) -> list[Path]:
    if data_path.is_file():
        return [data_path]
    return sorted(data_path.glob("*.parquet"))


def _parse_filename_metadata(path: Path) -> tuple[str, str, int, int]:
    """
    Parse filename: DATABASE_MODEL_ctx{CONTEXT}_pred{PREDICTION}_conformal.parquet
    Returns: (database, model, context, prediction)
    """
    name = path.stem
    match = re.match(
        r"^(?P<database>[^_]+)_(?P<model>.+)_ctx(?P<context>\d+)_pred(?P<pred>\d+)_conformal$",
        name,
    )
    if not match:
        raise ValueError(f"Cannot parse filename: {name}")
    database = match.group("database")
    model = match.group("model")
    context = int(match.group("context"))
    pred = int(match.group("pred"))
    return database, model, context, pred


def _quantile_columns(df: pd.DataFrame) -> list[tuple[str, float]]:
    quantiles = []
    for col in df.columns:
        if col.startswith("predicted_p"):
            level = col.replace("predicted_p", "")
            if level.isdigit():
                quantiles.append((col, float(level) / 100.0))
    return sorted(quantiles, key=lambda x: x[1])


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def _crps_from_quantiles(
    y_true: np.ndarray,
    quantile_preds: list[tuple[float, np.ndarray]],
) -> np.ndarray:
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


def compute_per_item_metrics(
    parquet_paths: list[Path],
    seasonality: int,
) -> pd.DataFrame:
    """
    Compute MASE and CRPS for each item_id in each parquet file.
    
    Returns:
        DataFrame with columns: database, model, context_length, prediction_length,
                                item_id, n, MASE, CRPS, source_file
    """
    all_results = []
    
    for path in parquet_paths:
        logger.info(f"Processing {path.name}")
        database, model, context, pred = _parse_filename_metadata(path)
        
        df = pd.read_parquet(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            logger.warning(f"Skipping {path.name}: missing columns {missing}")
            continue
        
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.dropna(subset=["datetime"])
        
        quantile_cols = _quantile_columns(df)
        if quantile_cols:
            quantile_arrays = [(q, df[col].to_numpy()) for col, q in quantile_cols]
            df["crps"] = _crps_from_quantiles(df["y_true"].to_numpy(), quantile_arrays)
        else:
            df["crps"] = np.nan
        
        for item_id, group in df.groupby("item_id"):
            group = group.sort_values("datetime")
            series = group.groupby("datetime")["y_true"].median().to_numpy()
            scale = _mase_scale(series, seasonality)
            errors = np.abs(group["y_true"].to_numpy() - group["y_pred"].to_numpy())
            mase = float(np.mean(errors) / scale) if np.isfinite(scale) else float("nan")
            crps = float(np.nanmean(group["crps"].to_numpy()))
            
            all_results.append({
                "database": database,
                "model": model,
                "context_length": context,
                "prediction_length": pred,
                "item_id": str(item_id),
                "n": int(len(group)),
                "MASE": mase,
                "CRPS": crps,
                "source_file": path.name,
            })
    
    return pd.DataFrame(all_results)


def aggregate_by_model_context_pred(per_item_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-item metrics by model, context_length, prediction_length.
    Computes weighted mean across all databases and items.
    
    Returns:
        DataFrame with columns: model, context_length, prediction_length,
                                n_total, MASE_mean, CRPS_mean
    """
    grouped = per_item_df.groupby(["model", "context_length", "prediction_length"])
    results = []
    
    for keys, group in grouped:
        model, context, pred = keys
        results.append({
            "model": model,
            "context_length": int(context),
            "prediction_length": int(pred),
            "n_total": int(group["n"].sum()),
            "n_items": int(len(group)),
            "MASE_mean": float(np.average(group["MASE"], weights=group["n"])),
            "CRPS_mean": float(np.average(group["CRPS"], weights=group["n"])),
        })
    
    return pd.DataFrame(results)


def aggregate_by_database(per_item_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-item metrics by database (disease).
    Computes weighted mean across all models, contexts, predictions, and items.
    
    Returns:
        DataFrame with columns: database, n_total, n_items, MASE_mean, CRPS_mean
    """
    grouped = per_item_df.groupby("database")
    results = []
    
    for database, group in grouped:
        results.append({
            "database": database,
            "n_total": int(group["n"].sum()),
            "n_items": int(len(group)),
            "MASE_mean": float(np.average(group["MASE"], weights=group["n"])),
            "CRPS_mean": float(np.average(group["CRPS"], weights=group["n"])),
        })
    
    return pd.DataFrame(results).sort_values("database")


def aggregate_by_database_model(per_item_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-item metrics by database and model.
    Computes weighted mean across contexts, predictions, and items.
    
    Returns:
        DataFrame with columns: database, model, n_total, n_items, MASE_mean, CRPS_mean
    """
    grouped = per_item_df.groupby(["database", "model"])
    results = []
    
    for keys, group in grouped:
        database, model = keys
        results.append({
            "database": database,
            "model": model,
            "n_total": int(group["n"].sum()),
            "n_items": int(len(group)),
            "MASE_mean": float(np.average(group["MASE"], weights=group["n"])),
            "CRPS_mean": float(np.average(group["CRPS"], weights=group["n"])),
        })
    
    return pd.DataFrame(results)


def create_multiindex_table(
    agg_df: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    """
    Create a multi-index table: models x (context, prediction) combinations.
    
    Returns:
        DataFrame with models as index, columns as MultiIndex of (context, pred)
    """
    pivot = agg_df.pivot_table(
        index="model",
        columns=["context_length", "prediction_length"],
        values=f"{metric}_mean",
    )
    return pivot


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


def _format_ranked_cells(values: list[float]) -> list[str]:
    """Format cells with best in bold, second-best in italic."""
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
        elif idx == best_idx:
            formatted.append(f"\\bfseries {val:.4f}")
        elif second_idx is not None and idx == second_idx:
            formatted.append(f"\\itshape {val:.4f}")
        else:
            formatted.append(f"{val:.4f}")
    return formatted


def write_latex_multiindex_table(
    pivot_df: pd.DataFrame,
    output_path: Path,
    caption: str,
    label: str,
) -> None:
    """
    Write a LaTeX table with multi-index columns (context, prediction).
    Formats best and second-best values per column (configuration).
    """
    if pivot_df.empty:
        return
    
    # Reindex rows with model labels
    pivot_df = pivot_df.copy()
    pivot_df.index = [_model_label(idx) for idx in pivot_df.index]
    
    # Extract column multi-index
    col_tuples = pivot_df.columns.tolist()
    contexts = sorted(set(ctx for ctx, _ in col_tuples))
    preds = sorted(set(pred for _, pred in col_tuples))
    
    lines = []
    lines.append("\\begin{table*}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\resizebox{\\linewidth}{!}{")
    
    # Build column spec: l for model, then S for each (ctx, pred) combo
    n_cols = len(col_tuples)
    column_spec = "l" + "S" * n_cols
    lines.append(f"\\begin{{tabular}}{{{column_spec}}}")
    lines.append("\\toprule")
    
    # Header row 1: context labels spanning multiple columns
    header1 = ["{Model}"]
    for ctx in contexts:
        count = sum(1 for c, _ in col_tuples if c == ctx)
        header1.append(f"\\multicolumn{{{count}}}{{c}}{{Context {ctx}}}")
    lines.append(" & ".join(header1) + " \\\\")
    
    # Header row 2: prediction labels
    header2 = ["{Prediction}"]
    for ctx in contexts:
        for pred in preds:
            if (ctx, pred) in col_tuples:
                header2.append(f"{{{pred}}}")
    lines.append(" & ".join(header2) + " \\\\")
    lines.append("\\midrule")
    
    # Build column-wise ranking lookup
    # For each column, find best and second-best model
    col_ranking = {}
    for col in col_tuples:
        col_values = pivot_df[col].values
        valid = [(idx, val) for idx, val in enumerate(col_values) if np.isfinite(val)]
        if not valid:
            col_ranking[col] = (None, None)
            continue
        sorted_vals = sorted(valid, key=lambda x: x[1])
        best_idx = sorted_vals[0][0]
        second_idx = sorted_vals[1][0] if len(sorted_vals) > 1 else None
        col_ranking[col] = (best_idx, second_idx)
    
    # Data rows
    for model_idx, (model_name, row) in enumerate(pivot_df.iterrows()):
        formatted_cells = [str(model_name)]
        for ctx in contexts:
            for pred in preds:
                col = (ctx, pred)
                if col not in col_tuples:
                    continue
                val = row[col]
                if not np.isfinite(val):
                    formatted_cells.append("")
                else:
                    best_idx, second_idx = col_ranking[col]
                    if best_idx is not None and model_idx == best_idx:
                        formatted_cells.append(f"\\bfseries {val:.4f}")
                    elif second_idx is not None and model_idx == second_idx:
                        formatted_cells.append(f"\\itshape {val:.4f}")
                    else:
                        formatted_cells.append(f"{val:.4f}")
        lines.append(" & ".join(formatted_cells) + " \\\\")
    
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("}")
    lines.append("\\end{table*}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def write_latex_database_table(
    database_df: pd.DataFrame,
    output_path: Path,
    caption: str,
    label: str,
) -> None:
    """
    Write a LaTeX table showing overall performance by database (disease).
    """
    if database_df.empty:
        return
    
    database_df = database_df.copy().sort_values("MASE_mean")
    
    lines = []
    lines.append("\\begin{table*}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\centering")
    lines.append("\\begin{tabular}{lSSS}")
    lines.append("\\toprule")
    lines.append("{Database} & {N Items} & {MASE} & {CRPS} \\\\")
    lines.append("\\midrule")
    
    # Rank by MASE and CRPS separately for formatting
    mase_values = database_df["MASE_mean"].tolist()
    crps_values = database_df["CRPS_mean"].tolist()
    mase_formatted = _format_ranked_cells(mase_values)
    crps_formatted = _format_ranked_cells(crps_values)
    
    for idx, (_, row) in enumerate(database_df.iterrows()):
        database = row["database"]
        n_items = int(row["n_items"])
        line = f"{database} & {n_items} & {mase_formatted[idx]} & {crps_formatted[idx]} \\\\"        
        lines.append(line)
    
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def write_latex_database_model_table(
    database_model_df: pd.DataFrame,
    metric: str,
    output_path: Path,
    caption: str,
    label: str,
) -> None:
    """
    Write a LaTeX table showing each model's performance per database.
    Rows: databases, Columns: models
    """
    if database_model_df.empty:
        return
    
    pivot = database_model_df.pivot(
        index="database",
        columns="model",
        values=f"{metric}_mean",
    )
    
    # Order columns by model label
    ordered_cols = sorted(pivot.columns, key=lambda name: _model_label(name))
    pivot = pivot[ordered_cols]
    pivot = pivot.sort_values(by=pivot.columns[0])  # Sort by first model column
    
    model_labels = [_model_label(col) for col in pivot.columns]
    
    lines = []
    lines.append("\\begin{table*}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\resizebox{\\linewidth}{!}{")
    
    column_spec = "l" + "S" * len(pivot.columns)
    lines.append(f"\\begin{{tabular}}{{{column_spec}}}")
    lines.append("\\toprule")
    
    header = " & ".join(["Database"] + [f"{{{label}}}" for label in model_labels])
    lines.append(header + " \\\\")
    lines.append("\\midrule")
    
    for database, row in pivot.iterrows():
        values = [row[col] for col in pivot.columns]
        formatted = _format_ranked_cells(values)
        line = " & ".join([str(database)] + formatted)
        lines.append(line + " \\\\")
    
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("}")
    lines.append("\\end{table*}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def create_autorank_plot(
    per_item_df: pd.DataFrame,
    metric: str,
    output_dir: Path,
) -> None:
    """
    Create autorank critical distance diagram for the specified metric.
    Each row is a unique (database, item_id, context_length, prediction_length) sample.
    """
    logger.info(f"Creating autorank plot for {metric}...")
    
    # Pivot: rows = (database, item_id, context, prediction), columns = model, values = metric
    # Each sample is a unique time series forecast configuration
    pivot = per_item_df.pivot_table(
        index=["database", "item_id", "context_length", "prediction_length"],
        columns="model",
        values=metric,
        aggfunc="first",  # Each combo should have one value
    )
    
    # Drop rows with any missing models
    pivot_complete = pivot.dropna()
    
    if pivot_complete.empty:
        logger.warning(f"No complete rows for autorank with {metric}. Skipping.")
        return
    
    if len(pivot_complete.columns) < 2:
        logger.warning(f"Insufficient models ({len(pivot_complete.columns)}) for autorank. Skipping.")
        return
    
    logger.info(f"Autorank input: {len(pivot_complete)} complete samples (database, item, ctx, pred), {len(pivot_complete.columns)} models")
    
    # Rename columns to readable labels
    pivot_labeled = pivot_complete.rename(columns=_model_label)
    
    try:
        result = autorank(pivot_labeled, alpha=0.05, verbose=False, order="ascending")
        
        # Save CD diagram
        # Note: plot_stats creates its own figure, so we don't create one first
        ax = plot_stats(result)
        fig = ax.get_figure()
        fig.set_size_inches(6.85, 3.5)
        plt.rcParams.update({
            "font.family": "serif",          # Use a serif font like Times New Roman
            "font.serif": ["Times"],  # Specifically Times New Roman
            "text.usetex": True,             # Use LaTeX for text rendering
            "pgf.texsystem": "pdflatex",     # Ensure we use pdflatex for generating the plot
            "pgf.rcfonts": False,             # Disable the use of rcParams fonts (use LaTeX's fonts)
            "pgf.texsystem": "pdflatex"

        })
        fig.savefig(output_dir / f"{metric.lower()}_autorank_cd.pdf", format="pdf", bbox_inches="tight", dpi=150)
        plt.close(fig)
        logger.info(f"Saved CD diagram to {output_dir / f'{metric.lower()}_autorank_cd.pdf'}")
        
        # Save report
        report = create_report(result)
        if report:
            (output_dir / f"{metric.lower()}_autorank_report.txt").write_text(report)
            logger.info(f"Saved autorank report to {output_dir / f'{metric.lower()}_autorank_report.txt'}")
        else:
            logger.warning("Autorank report returned None")
        
        # Save ranks CSV
        ranks_df = pd.DataFrame({
            "model": result.rankdf.index,
            "mean_rank": result.rankdf["meanrank"].values,
        })
        ranks_df.to_csv(output_dir / f"{metric.lower()}_autorank_ranks.csv", index=False)
        logger.info(f"Saved ranks to {output_dir / f'{metric.lower()}_autorank_ranks.csv'}")
        
    except Exception as e:
        logger.error(f"Autorank failed for {metric}: {e}")


def create_coverage_comparison_plot(
    parquet_paths: list[Path],
    output_dir: Path,
) -> None:
    """
    Create a grouped bar plot comparing coverage of model prediction intervals
    vs adaptive conformal prediction (ACP) intervals.
    """
    logger.info("Creating coverage comparison plot...")
    
    coverage_data = []
    
    for path in parquet_paths:
        df = pd.read_parquet(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            logger.warning(f"Skipping {path.name}: missing columns {missing}")
            continue
        
        database, model, context, pred = _parse_filename_metadata(path)
        
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.dropna(subset=["datetime"])
        
        # Calculate conformal coverage (y_lower and y_upper from conformal predictions)
        if "y_lower" in df.columns and "y_upper" in df.columns:
            conformal_coverage = (
                ((df["y_true"] >= df["y_lower"]) & (df["y_true"] <= df["y_upper"])).sum()
                / len(df)
            )
            conformal_mean_width = float((df["y_upper"] - df["y_lower"]).mean())
        else:
            conformal_coverage = np.nan
            conformal_mean_width = np.nan
        
        # Calculate probabilistic coverage from quantile columns (p10 to p90)
        quantile_cols = sorted([col for col in df.columns if col.startswith("predicted_p")])
        if len(quantile_cols) >= 2:
            # Use min and max quantile columns (e.g., predicted_p10 and predicted_p90)
            min_col = quantile_cols[0]
            max_col = quantile_cols[-1]
            probabilistic_coverage = (
                ((df["y_true"] >= df[min_col]) & (df["y_true"] <= df[max_col])).sum()
                / len(df)
            )
            probabilistic_mean_width = float((df[max_col] - df[min_col]).mean())
        else:
            probabilistic_coverage = np.nan
            probabilistic_mean_width = np.nan
        
        coverage_data.append({
            "database": database,
            "model": model,
            "context_length": context,
            "prediction_length": pred,
            "conformal_coverage": conformal_coverage,
            "probabilistic_coverage": probabilistic_coverage,
            "conformal_mean_width": conformal_mean_width,
            "probabilistic_mean_width": probabilistic_mean_width,
            "n_samples": len(df),
        })
    
    coverage_df = pd.DataFrame(coverage_data)
    
    # Aggregate by model (average across all databases, contexts, horizons)
    model_coverage = coverage_df.groupby("model").agg({
        "conformal_coverage": "mean",
        "probabilistic_coverage": "mean",
        "conformal_mean_width": "mean",
        "probabilistic_mean_width": "mean",
        "n_samples": "sum",
    }).reset_index()
    
    # Apply model label
    model_coverage["model_label"] = model_coverage["model"].apply(_model_label)
    model_coverage = model_coverage.sort_values("conformal_coverage", ascending=False)
    
    # Create grouped bar plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(model_coverage))
    width = 0.35
    
    # Plot conformal coverage
    bars1 = ax.bar(x - width/2, model_coverage["conformal_coverage"] * 100, width,
                   label="Adaptive Conformal Prediction (ACP)", 
                   color="steelblue", alpha=0.8)
    
    # Plot probabilistic coverage
    bars2 = ax.bar(x + width/2, model_coverage["probabilistic_coverage"] * 100, width,
                   label="Probabilistic Prediction (Quantiles)", 
                   color="coral", alpha=0.8)
    
    # Labels and formatting
    ax.set_xlabel("Model", fontsize=12, fontweight="bold")
    ax.set_ylabel("Coverage (%)", fontsize=12, fontweight="bold")
    ax.set_title("Prediction Coverage Comparison: Conformal vs Probabilistic", 
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_coverage["model_label"], rotation=45, ha="right")
    ax.set_ylim([0, 105])
    ax.axhline(y=90, color="red", linestyle="--", linewidth=1.5, alpha=0.6, label="90% nominal coverage")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:  # Only show label if there's a value
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f"{height:.1f}%",
                       ha="center", va="bottom", fontsize=8, fontweight="bold")
    
    plt.tight_layout()
    fig.savefig(output_dir / "coverage_comparison.pdf", format="pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved coverage comparison plot to {output_dir / 'coverage_comparison.pdf'}")

    # Create coverage (x-axis) vs mean interval width (y-axis) plot
    # Two points per model: conformal (circle) and probabilistic (triangle), connected by a line
    fig, ax = plt.subplots(figsize=(12, 7))

    cmap = plt.get_cmap("tab20")
    marker_map = {
        "conformal": "o",
        "probabilistic": "^",
    }

    for idx, row in model_coverage.reset_index(drop=True).iterrows():
        model_label = row["model_label"]
        color = cmap(idx % 20)

        x_conf = row["conformal_coverage"] * 100
        y_conf = row["conformal_mean_width"]
        x_prob = row["probabilistic_coverage"] * 100
        y_prob = row["probabilistic_mean_width"]

        points = [
            ("conformal", x_conf, y_conf),
            ("probabilistic", x_prob, y_prob),
        ]
        valid_points = [(name, x, y) for name, x, y in points if np.isfinite(x) and np.isfinite(y)]

        if len(valid_points) == 2:
            ax.plot(
                [valid_points[0][1], valid_points[1][1]],
                [valid_points[0][2], valid_points[1][2]],
                color=color,
                alpha=0.5,
                linewidth=1.2,
            )

        for interval_type, x_val, y_val in valid_points:
            ax.scatter(
                x_val,
                y_val,
                color=color,
                marker=marker_map[interval_type],
                s=80,
                alpha=0.9,
            )

        if np.isfinite(x_conf) and np.isfinite(y_conf):
            ax.annotate(
                model_label,
                (x_conf, y_conf),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.9,
            )

    # Marker legend (interval type)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="gray", linestyle="", markersize=8, label="ACP interval"),
        plt.Line2D([0], [0], marker="^", color="gray", linestyle="", markersize=8, label="Probabilistic interval"),
        plt.Line2D([0], [0], color="gray", linewidth=1.2, alpha=0.7, label="Same model pair"),
    ]
    ax.legend(handles=legend_handles, loc="best", fontsize=10)

    ax.set_xlabel("Coverage (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Interval Width", fontsize=12, fontweight="bold")
    ax.set_title("Coverage vs Mean Interval Width by Model and Interval Type", fontsize=13, fontweight="bold")
    ax.axvline(x=90, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "coverage_vs_interval_width.pdf", format="pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved coverage vs width plot to {output_dir / 'coverage_vs_interval_width.pdf'}")
    
    # Save coverage data
    coverage_df.to_csv(output_dir / "coverage_by_config.csv", index=False)
    model_coverage.to_csv(output_dir / "coverage_by_model.csv", index=False)


def _filter_models(df: pd.DataFrame, include_models: str | None, exclude_models: str | None) -> pd.DataFrame:
    """
    Filter dataframe by model inclusion/exclusion rules.
    
    Args:
        df: Input dataframe with 'model' column
        include_models: Comma-separated list of models to include (if set, only these are kept)
        exclude_models: Comma-separated list of models to exclude
    
    Returns:
        Filtered dataframe
    """
    if include_models is not None:
        allowed = set(m.strip() for m in include_models.split(","))
        df = df[df["model"].isin(allowed)]
        logger.info(f"Included models: {allowed}")
    
    if exclude_models is not None:
        excluded = set(m.strip() for m in exclude_models.split(","))
        df = df[~df["model"].isin(excluded)]
        logger.info(f"Excluded models: {excluded}")
    
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = Path(args.cache_file)
    
    if args.use_cache and cache_file.exists():
        logger.info(f"Loading cached metrics from {cache_file}")
        per_item_df = pd.read_parquet(cache_file)
    else:
        input_paths = _iter_parquet_paths(data_path)
        if not input_paths:
            raise ValueError(f"No parquet files found in {data_path}")
        
        per_item_df = compute_per_item_metrics(input_paths, seasonality=args.seasonality)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        per_item_df.to_parquet(cache_file, index=False)
        logger.info(f"Saved per-item metrics to {cache_file}")
    
    # Apply model filtering
    per_item_df = _filter_models(per_item_df, args.include_models, args.exclude_models)
    if per_item_df.empty:
        logger.warning("No data remaining after model filtering. Exiting.")
        return
    
    per_item_df.to_csv(output_dir / "per_item_metrics.csv", index=False)
    
    agg_df = aggregate_by_model_context_pred(per_item_df)
    agg_df.to_csv(output_dir / "model_context_pred_aggregated.csv", index=False)
    
    mase_pivot = create_multiindex_table(agg_df, metric="MASE")
    crps_pivot = create_multiindex_table(agg_df, metric="CRPS")
    
    mase_pivot.to_csv(output_dir / "mase_multiindex.csv")
    crps_pivot.to_csv(output_dir / "crps_multiindex.csv")
    
    write_latex_multiindex_table(
        mase_pivot,
        output_path=output_dir / "mase_by_context_pred.tex",
        caption="MASE metric by model, context length, and prediction horizon (averaged across diseases).",
        label="tab:mase_context_pred",
    )
    
    write_latex_multiindex_table(
        crps_pivot,
        output_path=output_dir / "crps_by_context_pred.tex",
        caption="CRPS metric by model, context length, and prediction horizon (averaged across diseases).",
        label="tab:crps_context_pred",
    )
    
    # Database-level aggregation
    database_df = aggregate_by_database(per_item_df)
    database_df.to_csv(output_dir / "database_overall.csv", index=False)
    
    write_latex_database_table(
        database_df,
        output_path=output_dir / "database_overall.tex",
        caption="Overall performance by database (disease), averaged across all models, contexts, and prediction horizons.",
        label="tab:database_overall",
    )
    
    # Database-model aggregation
    database_model_df = aggregate_by_database_model(per_item_df)
    database_model_df.to_csv(output_dir / "database_model_aggregated.csv", index=False)
    
    write_latex_database_model_table(
        database_model_df,
        metric="MASE",
        output_path=output_dir / "mase_by_database_model.tex",
        caption="MASE metric by database and model (averaged across contexts and prediction horizons).",
        label="tab:mase_database_model",
    )
    
    write_latex_database_model_table(
        database_model_df,
        metric="CRPS",
        output_path=output_dir / "crps_by_database_model.tex",
        caption="CRPS metric by database and model (averaged across contexts and prediction horizons).",
        label="tab:crps_database_model",
    )
    
    # Autorank plots
    create_autorank_plot(per_item_df, "MASE", output_dir)
    create_autorank_plot(per_item_df, "CRPS", output_dir)
    
    # Coverage comparison plot
    input_paths = _iter_parquet_paths(data_path)
    # Filter parquet paths by models
    if args.include_models or args.exclude_models:
        include_set = set(m.strip() for m in args.include_models.split(",")) if args.include_models else None
        exclude_set = set(m.strip() for m in args.exclude_models.split(",")) if args.exclude_models else None
        filtered_paths = []
        for path in input_paths:
            try:
                _, model, _, _ = _parse_filename_metadata(path)
                if include_set is not None and model not in include_set:
                    continue
                if exclude_set is not None and model in exclude_set:
                    continue
                filtered_paths.append(path)
            except Exception as e:
                logger.warning(f"Could not parse path {path}: {e}")
        input_paths = filtered_paths
    
    create_coverage_comparison_plot(input_paths, output_dir)
    
    logger.info(f"Analysis complete. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
