from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from conformal_metrics import IntervalSpec


def _format_value(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float) and not pd.isna(value):
        return f"{value:.4f}"
    return "NA"


def _extract_overall(metrics_overall: pd.DataFrame, interval_type: str) -> dict:
    if metrics_overall is None or metrics_overall.empty:
        return {}
    if "interval_type" not in metrics_overall.columns:
        return {}
    subset = metrics_overall[metrics_overall["interval_type"] == interval_type]
    if subset.empty:
        return {}
    return subset.iloc[0].to_dict()


def generate_narrative(
    metrics_overall: pd.DataFrame,
    per_item_df: pd.DataFrame,
    model_spec: IntervalSpec,
    output_path: Path,
    file_label: str,
) -> None:
    conformal = _extract_overall(metrics_overall, "conformal")
    model = _extract_overall(metrics_overall, "model")

    has_model = bool(model_spec.lower and model_spec.upper and model_spec.alpha is not None)
    conformal_coverage = conformal.get("coverage")
    model_coverage = model.get("coverage")
    conformal_width = conformal.get("mean_width")
    model_width = model.get("mean_width")

    delta_coverage = None
    if conformal_coverage is not None and model_coverage is not None:
        delta_coverage = conformal_coverage - model_coverage

    delta_width = None
    if conformal_width is not None and model_width is not None:
        delta_width = conformal_width - model_width

    lines = []
    lines.append(f"# Conformal vs Model Report: {file_label}")
    lines.append("")
    lines.append("## Overview")
    lines.append(
        "This report summarizes interval quality metrics computed from the conformal prediction parquet "
        "and compares them to the model-provided probabilistic intervals when available. Results are "
        "descriptive and should be interpreted conservatively, especially when model interval columns "
        "are missing or when coverage targets differ between methods."
    )
    lines.append("")
    lines.append("## Interval Availability")
    if has_model:
        lines.append(
            f"Model interval columns detected: {model_spec.lower} / {model_spec.upper} "
            f"with target coverage {1.0 - float(model_spec.alpha):.2f}."
        )
    else:
        lines.append(
            "Model interval columns were not detected (predicted_p05/p95 or predicted_p10/p90 missing). "
            "Comparisons to model intervals are omitted."
        )
    lines.append("")
    lines.append("## Overall Metrics (Weighted by Item Size)")
    lines.append("- Conformal coverage: " + _format_value(conformal_coverage))
    lines.append("- Conformal mean width: " + _format_value(conformal_width))
    lines.append("- Conformal CWC: " + _format_value(conformal.get("cwc")))
    if has_model:
        lines.append("- Model coverage: " + _format_value(model_coverage))
        lines.append("- Model mean width: " + _format_value(model_width))
        lines.append("- Model CWC: " + _format_value(model.get("cwc")))
        lines.append("- Coverage delta (conformal - model): " + _format_value(delta_coverage))
        lines.append("- Mean width delta (conformal - model): " + _format_value(delta_width))
    lines.append("")
    lines.append("## Hypotheses (Conservative Interpretation)")
    lines.append(
        "- H1 (coverage improvement): Supported only if conformal coverage is meaningfully higher and "
        "closer to the nominal target without excessive width inflation."
    )
    lines.append(
        "- H2 (sharpness tradeoff): Supported only if conformal widths do not increase materially or if "
        "coverage gains justify the wider intervals."
    )
    lines.append(
        "- H3 (regime robustness): Supported only if surge and peak coverage do not degrade relative to "
        "baseline and remain near target."
    )
    lines.append(
        "- H4 (operational utility): Supported only if alert rates improve without increasing false alarms, "
        "and lead time is not reduced."
    )
    lines.append("")
    lines.append("## Notes and Limitations")
    lines.append(
        "- Metrics are computed from observed series and may be sensitive to data quality and missing values."
    )
    lines.append(
        "- Outbreak and surge regimes use rolling quantile thresholds; results can shift with the window size."
    )
    lines.append(
        "- When model interval columns are missing, only conformal metrics are reported."
    )
    lines.append("")
    lines.append("## Files Produced")
    lines.append("- Metrics tables (CSV/Parquet) in the output directory.")
    lines.append("- PDF plots in the output directory under plots/.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
