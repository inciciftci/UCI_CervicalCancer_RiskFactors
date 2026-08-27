from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from rich.console import Console
    from rich.table import Table

    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

METRIC_DECIMALS = 4

CSV_EXPORT_COLUMNS = [
    "Rank",
    "Model",
    "PR_AUC_Mean",
    "PR_AUC_Std",
    "MCC_Mean",
    "MCC_Std",
    "Recall_Mean",
    "Recall_Std",
    "Specificity_Mean",
    "Specificity_Std",
    "Precision_Mean",
    "F1_Mean",
    "ROC_AUC_Mean",
    "Balanced_Accuracy_Mean",
    "Accuracy_Mean",
    "Imbalance_Handling",
]

COMPARISON_EXPORT_COLUMNS = [
    "Model",
    "PR_AUC_Included",
    "PR_AUC_Excluded",
    "Delta_PR_AUC",
    "MCC_Included",
    "MCC_Excluded",
    "Delta_MCC",
    "Recall_Included",
    "Recall_Excluded",
    "Delta_Recall",
    "Specificity_Included",
    "Specificity_Excluded",
    "Delta_Specificity",
    "F1_Included",
    "F1_Excluded",
    "Delta_F1",
    "ROC_AUC_Included",
    "ROC_AUC_Excluded",
    "Delta_ROC_AUC",
]


def _fast_suffix(fast: bool) -> str:
    return "_fast" if fast else ""


def result_paths(fast: bool = False) -> dict[str, Path]:
    suffix = _fast_suffix(fast)
    return {
        "included": RESULTS_DIR / f"biopsy_dx_included{suffix}_results.csv",
        "excluded": RESULTS_DIR / f"biopsy_dx_excluded{suffix}_results.csv",
        "comparison": RESULTS_DIR / f"biopsy_dx_ablation_comparison{suffix}.csv",
        "report": RESULTS_DIR / f"biopsy_benchmark_report{suffix}.md",
    }


def threshold_tuning_paths(fast: bool = False) -> dict[str, Path]:
    suffix = _fast_suffix(fast)
    return {
        "folds": RESULTS_DIR / f"biopsy_threshold_tuning_folds{suffix}.csv",
        "summary": RESULTS_DIR / f"biopsy_threshold_tuning_summary{suffix}.csv",
        "report": RESULTS_DIR / f"biopsy_threshold_tuning_report{suffix}.md",
    }


def paired_comparison_paths(fast: bool = False) -> dict[str, Path]:
    suffix = _fast_suffix(fast)
    return {
        "folds": RESULTS_DIR / f"biopsy_logreg_vs_extratrees_paired_folds{suffix}.csv",
        "summary": RESULTS_DIR / f"biopsy_logreg_vs_extratrees_paired_summary{suffix}.csv",
        "report": RESULTS_DIR / f"biopsy_logreg_vs_extratrees_paired_report{suffix}.md",
    }


def _fmt(value, decimals: int = METRIC_DECIMALS) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, str):
        return value if value else "—"
    return f"{float(value):.{decimals}f}"


def _fmt_delta(value, decimals: int = METRIC_DECIMALS) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    sign = "+" if float(value) >= 0 else ""
    return f"{sign}{float(value):.{decimals}f}"


def prepare_results_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Add Rank and select export columns; sort by PR-AUC then MCC then Recall."""
    if df.empty:
        return pd.DataFrame(columns=CSV_EXPORT_COLUMNS)

    table = df.copy()
    if "Rank" in table.columns:
        table = table.drop(columns=["Rank"])
    table = table.sort_values(
        ["PR_AUC_Mean", "MCC_Mean", "Recall_Mean"],
        ascending=False,
    ).reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))

    for col in CSV_EXPORT_COLUMNS:
        if col not in table.columns:
            table[col] = np.nan
    return table[CSV_EXPORT_COLUMNS]


def build_comparison_export(
    included: pd.DataFrame,
    excluded: pd.DataFrame,
    comparison: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build comparison CSV with Delta = Included - Excluded."""
    inc = included.set_index("Model")
    exc = excluded.set_index("Model")
    models = sorted(set(inc.index) & set(exc.index))

    rows = []
    for model in models:
        row = {"Model": model}
        for metric in ("PR_AUC", "MCC", "Recall", "Specificity", "F1", "ROC_AUC"):
            mean_col = f"{metric}_Mean" if metric != "PR_AUC" else "PR_AUC_Mean"
            if metric == "PR_AUC":
                mean_col = "PR_AUC_Mean"
            inc_val = float(inc.loc[model, mean_col])
            exc_val = float(exc.loc[model, mean_col])
            row[f"{metric}_Included"] = inc_val
            row[f"{metric}_Excluded"] = exc_val
            row[f"Delta_{metric}"] = inc_val - exc_val
        rows.append(row)

    export = pd.DataFrame(rows)
    export = export.sort_values("Delta_PR_AUC", ascending=False).reset_index(drop=True)

    for col in COMPARISON_EXPORT_COLUMNS:
        if col not in export.columns:
            export[col] = np.nan
    return export[COMPARISON_EXPORT_COLUMNS]


def save_results_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    prepare_results_csv(df).to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def save_comparison_csv(export: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def _console() -> "Console":
    return Console()


def _print_rich_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    console = _console()
    table = Table(title=title, show_header=True, header_style="bold")
    for header in headers:
        table.add_column(header)
    for row in rows:
        table.add_row(*row)
    console.print(table)


def _print_plain_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    print(f"\n{title}")
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(header_line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))


def _print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    if _RICH_AVAILABLE:
        _print_rich_table(title, headers, rows)
    else:
        _print_plain_table(title, headers, rows)


def print_primary_benchmark(df: pd.DataFrame) -> None:
    """Compact primary benchmark table (Dx Included)."""
    table = prepare_results_csv(df)
    if table.empty:
        print("No primary benchmark results.")
        return

    rows = [
        [
            str(r.Model),
            _fmt(r.PR_AUC_Mean),
            _fmt(r.MCC_Mean),
            _fmt(r.Recall_Mean),
            _fmt(r.Specificity_Mean),
            _fmt(r.F1_Mean),
        ]
        for r in table.itertuples(index=False)
    ]
    _print_table(
        "PRIMARY BENCHMARK — BIOPSY / Dx INCLUDED",
        ["Model", "PR-AUC", "MCC", "Recall", "Spec.", "F1"],
        rows,
    )

    rows2 = [
        [
            str(r.Model),
            _fmt(r.ROC_AUC_Mean),
            _fmt(r.Balanced_Accuracy_Mean),
            _fmt(r.Precision_Mean),
            _fmt(r.Accuracy_Mean),
            _fmt(r.PR_AUC_Std),
            _fmt(r.MCC_Std),
        ]
        for r in table.itertuples(index=False)
    ]
    _print_table(
        "Secondary Metrics & Std",
        ["Model", "ROC-AUC", "Bal. Acc.", "Precision", "Accuracy", "PR-AUC Std", "MCC Std"],
        rows2,
    )

    imb_rows = [[str(r.Model), str(r.Imbalance_Handling)] for r in table.itertuples(index=False)]
    _print_table("Imbalance Strategy", ["Model", "Strategy"], imb_rows)


def print_ablation_excluded(df: pd.DataFrame) -> None:
    """Compact ablation table (Dx Excluded)."""
    table = prepare_results_csv(df)
    if table.empty:
        print("No Dx ablation (excluded) results.")
        return

    rows = [
        [
            str(r.Model),
            _fmt(r.PR_AUC_Mean),
            _fmt(r.MCC_Mean),
            _fmt(r.Recall_Mean),
            _fmt(r.Specificity_Mean),
            _fmt(r.F1_Mean),
        ]
        for r in table.itertuples(index=False)
    ]
    _print_table(
        "DX ABLATION — Dx Excluded (Sensitivity Analysis)",
        ["Model", "PR-AUC", "MCC", "Recall", "Spec.", "F1"],
        rows,
    )


def print_ablation_comparison(export: pd.DataFrame) -> None:
    """Compact included vs excluded comparison."""
    if export.empty:
        print("No Dx ablation comparison results.")
        return

    rows1 = [
        [
            str(r.Model),
            _fmt(r.PR_AUC_Included),
            _fmt(r.PR_AUC_Excluded),
            _fmt_delta(r.Delta_PR_AUC),
            _fmt(r.MCC_Included),
            _fmt(r.MCC_Excluded),
            _fmt_delta(r.Delta_MCC),
        ]
        for r in export.itertuples(index=False)
    ]
    _print_table(
        "DX ABLATION — INCLUDED vs EXCLUDED",
        ["Model", "PR-AUC Inc.", "PR-AUC Exc.", "Δ PR-AUC", "MCC Inc.", "MCC Exc.", "Δ MCC"],
        rows1,
    )

    rows2 = [
        [
            str(r.Model),
            _fmt(r.Recall_Included),
            _fmt(r.Recall_Excluded),
            _fmt_delta(r.Delta_Recall),
            _fmt(r.Specificity_Included),
            _fmt(r.Specificity_Excluded),
            _fmt_delta(r.Delta_Specificity),
            _fmt(r.F1_Included),
            _fmt(r.F1_Excluded),
            _fmt_delta(r.Delta_F1),
        ]
        for r in export.itertuples(index=False)
    ]
    _print_table(
        "Dx Ablation — Recall / Specificity / F1",
        [
            "Model",
            "Recall Inc.",
            "Recall Exc.",
            "Δ Recall",
            "Spec. Inc.",
            "Spec. Exc.",
            "Δ Spec.",
            "F1 Inc.",
            "F1 Exc.",
            "Δ F1",
        ],
        rows2,
    )


def _baseline_pr_auc(df: pd.DataFrame) -> Optional[float]:
    baseline = df.loc[df["Model"] == "Baseline", "PR_AUC_Mean"]
    if baseline.empty:
        return None
    return float(baseline.iloc[0])


def _markdown_table(df: pd.DataFrame, metric_cols: list[tuple[str, str]]) -> str:
    """Build a simple markdown table from metric column pairs (header, col_name)."""
    headers = ["Model"] + [h for h, _ in metric_cols]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row["Model"])]
        for _, col in metric_cols:
            cells.append(_fmt(row[col]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _benchmark_summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No results available._"

    table = prepare_results_csv(df)
    lines = []
    best_pr = table.loc[table["PR_AUC_Mean"].idxmax()]
    best_mcc = table.loc[table["MCC_Mean"].idxmax()]
    best_recall = table.loc[table["Recall_Mean"].idxmax()]
    best_spec = table.loc[table["Specificity_Mean"].idxmax()]

    lines.append(
        f"- Best PR-AUC: {best_pr['Model']} — {_fmt(best_pr['PR_AUC_Mean'])}"
    )
    lines.append(f"- Best MCC: {best_mcc['Model']} — {_fmt(best_mcc['MCC_Mean'])}")
    lines.append(
        f"- Highest Recall: {best_recall['Model']} — {_fmt(best_recall['Recall_Mean'])}"
    )
    lines.append(
        f"- Highest Specificity: {best_spec['Model']} — {_fmt(best_spec['Specificity_Mean'])}"
    )

    baseline_pr = _baseline_pr_auc(table)
    if baseline_pr is not None:
        lines.append(f"\n- Baseline PR-AUC: {_fmt(baseline_pr)}")
        for _, row in table.iterrows():
            if row["Model"] == "Baseline":
                continue
            gain = float(row["PR_AUC_Mean"]) - baseline_pr
            lines.append(
                f"- {row['Model']} PR_AUC_Gain_vs_Baseline: {_fmt_delta(gain)}"
            )

    return "\n".join(lines)


def write_markdown_report(
    included: Optional[pd.DataFrame] = None,
    excluded: Optional[pd.DataFrame] = None,
    comparison: Optional[pd.DataFrame] = None,
    config=None,
    fast: bool = False,
    paths: Optional[dict[str, Path]] = None,
) -> Path:
    """Write or update biopsy_benchmark_report.md from available result frames."""
    paths = paths or result_paths(fast)
    report_path = paths["report"]

    if included is None and paths["included"].exists():
        included = pd.read_csv(paths["included"])
    if excluded is None and paths["excluded"].exists():
        excluded = pd.read_csv(paths["excluded"])
    if comparison is None and paths["comparison"].exists():
        comparison = pd.read_csv(paths["comparison"])

    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5

    sections = [
        "# Biopsy Outcome Prediction Benchmark",
        "",
        "## Experimental Setup",
        "",
        "Target: Biopsy",
        "",
        "Primary experiment:",
        "Dx Included",
        "",
        "Ablation experiment:",
        "Dx Excluded",
        "",
        "Cross-validation:",
        f"{cv_splits}x{cv_repeats} RepeatedStratifiedKFold",
        "",
        "Primary metric:",
        "PR-AUC / Average Precision",
        "",
        "Secondary metrics:",
        "MCC, Recall, Specificity, Precision, F1, ROC-AUC, Balanced Accuracy",
        "",
        "Classification threshold:",
        "0.5",
        "",
    ]

    if included is not None and not included.empty:
        inc_table = prepare_results_csv(included)
        sections.extend([
            "## Primary Benchmark — Dx Included",
            "",
            _markdown_table(
                inc_table,
                [
                    ("PR-AUC", "PR_AUC_Mean"),
                    ("MCC", "MCC_Mean"),
                    ("Recall", "Recall_Mean"),
                    ("Specificity", "Specificity_Mean"),
                    ("F1", "F1_Mean"),
                    ("ROC-AUC", "ROC_AUC_Mean"),
                    ("Bal. Acc.", "Balanced_Accuracy_Mean"),
                ],
            ),
            "",
            "## Benchmark Summary",
            "",
            _benchmark_summary(inc_table),
            "",
        ])

    if excluded is not None and not excluded.empty:
        exc_table = prepare_results_csv(excluded)
        sections.extend([
            "## Dx Ablation — Dx Excluded",
            "",
            _markdown_table(
                exc_table,
                [
                    ("PR-AUC", "PR_AUC_Mean"),
                    ("MCC", "MCC_Mean"),
                    ("Recall", "Recall_Mean"),
                    ("Specificity", "Specificity_Mean"),
                    ("F1", "F1_Mean"),
                    ("ROC-AUC", "ROC_AUC_Mean"),
                ],
            ),
            "",
        ])

    if comparison is not None and not comparison.empty:
        comp = comparison.copy()
        rename_map = {
            "PR_AUC_Included": "PR-AUC Inc.",
            "PR_AUC_Excluded": "PR-AUC Exc.",
            "Delta_PR_AUC": "Δ PR-AUC",
            "MCC_Included": "MCC Inc.",
            "MCC_Excluded": "MCC Exc.",
            "Delta_MCC": "Δ MCC",
            "Recall_Included": "Recall Inc.",
            "Recall_Excluded": "Recall Exc.",
            "Delta_Recall": "Δ Recall",
            "Specificity_Included": "Spec. Inc.",
            "Specificity_Excluded": "Spec. Exc.",
            "Delta_Specificity": "Δ Spec.",
            "F1_Included": "F1 Inc.",
            "F1_Excluded": "F1 Exc.",
            "Delta_F1": "Δ F1",
            "ROC_AUC_Included": "ROC-AUC Inc.",
            "ROC_AUC_Excluded": "ROC-AUC Exc.",
            "Delta_ROC_AUC": "Δ ROC-AUC",
        }
        display_cols = [c for c in COMPARISON_EXPORT_COLUMNS if c in comp.columns]
        headers = ["Model"] + [rename_map.get(c, c) for c in display_cols if c != "Model"]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in comp.iterrows():
            cells = [str(row["Model"])]
            for col in display_cols:
                if col == "Model":
                    continue
                val = row[col]
                cells.append(_fmt_delta(val) if col.startswith("Delta_") else _fmt(val))
            lines.append("| " + " | ".join(cells) + " |")

        sections.extend([
            "## Dx Contribution",
            "",
            "\n".join(lines),
            "",
            "_Positive delta (Included − Excluded) indicates Dx information improved model performance._",
            "",
        ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def print_saved_paths(
    *,
    primary: Optional[Path] = None,
    excluded: Optional[Path] = None,
    comparison: Optional[Path] = None,
    report: Optional[Path] = None,
) -> None:
    print("\nResults saved:")
    if primary is not None:
        print(f"\nPrimary benchmark:\n  {primary}")
    if excluded is not None:
        print(f"\nDx ablation (excluded):\n  {excluded}")
    if comparison is not None:
        print(f"\nDx ablation comparison:\n  {comparison}")
    if report is not None:
        print(f"\nMarkdown report:\n  {report}")


def save_threshold_tuning_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def print_threshold_tuning(summary_df: pd.DataFrame) -> None:
    """Compact terminal tables for finalist threshold tuning."""
    if summary_df.empty:
        print("No threshold tuning results.")
        return

    rows1 = [
        [
            str(row["Model"]),
            _fmt(row["Threshold_Mean"]),
            _fmt(row["MCC_0.5_Mean"]),
            _fmt(row["MCC_Tuned_Mean"]),
            _fmt(row["Recall_0.5_Mean"]),
            _fmt(row["Recall_Tuned_Mean"]),
            _fmt(row["Specificity_Tuned_Mean"]),
        ]
        for _, row in summary_df.iterrows()
    ]
    _print_table(
        "FINALIST THRESHOLD TUNING — BIOPSY / Dx INCLUDED",
        [
            "Model",
            "Threshold",
            "MCC 0.5",
            "MCC Tuned",
            "Recall 0.5",
            "Recall Tuned",
            "Spec Tuned",
        ],
        rows1,
    )

    rows2 = [
        [
            str(row["Model"]),
            _fmt(row["Precision_Tuned_Mean"]),
            _fmt(row["F1_Tuned_Mean"]),
            _fmt(row["PR_AUC_Mean"]),
            _fmt(row["Threshold_Std"]),
            _fmt(row["Recall_Constraint_Success_Rate"]),
        ]
        for _, row in summary_df.iterrows()
    ]
    _print_table(
        "Threshold Tuning — Secondary",
        ["Model", "Precision", "F1", "PR-AUC", "Threshold Std", "Recall Constraint SR"],
        rows2,
    )


def write_threshold_tuning_report(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    config=None,
    strategy: str = "recall60_mcc",
    fast: bool = False,
    paths: Optional[dict[str, Path]] = None,
) -> Path:
    """Write biopsy_threshold_tuning_report.md from tuning results."""
    paths = paths or threshold_tuning_paths(fast)
    report_path = paths["report"]

    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5
    inner_splits = getattr(config, "inner_cv_n_splits", 5) if config else 5
    recall_min = getattr(config, "threshold_recall_min", 0.60) if config else 0.60

    strategy_desc = {
        "recall60_mcc": f"Recall >= {recall_min:.2f}, then maximize MCC",
        "max_mcc": "Maximize MCC",
        "max_f1": "Maximize F1",
    }.get(strategy, strategy)

    sections = [
        "# Biopsy Threshold Tuning — Finalist Models",
        "",
        "## Experimental Setup",
        "",
        "Primary scenario: Dx Included",
        f"Outer CV: {cv_splits}x{cv_repeats} RepeatedStratifiedKFold",
        f"Inner threshold CV: StratifiedKFold (n_splits={inner_splits})",
        "Threshold selection data: outer-training OOF predictions only",
        "Default threshold: 0.50",
        f"Threshold strategy: {strategy_desc}",
        "",
        "## Finalist Models",
        "",
        "- ExtraTrees",
        "- LogReg-L2",
        "- Stacking",
        "",
    ]

    if not summary_df.empty:
        sections.extend([
            "## Default vs Tuned Threshold",
            "",
            _markdown_table(
                summary_df,
                [
                    ("Threshold Mean", "Threshold_Mean"),
                    ("MCC 0.5", "MCC_0.5_Mean"),
                    ("MCC Tuned", "MCC_Tuned_Mean"),
                    ("Δ MCC", "Delta_MCC"),
                    ("Recall 0.5", "Recall_0.5_Mean"),
                    ("Recall Tuned", "Recall_Tuned_Mean"),
                    ("Δ Recall", "Delta_Recall"),
                    ("F1 0.5", "F1_0.5_Mean"),
                    ("F1 Tuned", "F1_Tuned_Mean"),
                    ("Δ F1", "Delta_F1"),
                ],
            ),
            "",
            "## Recall–Specificity Trade-off",
            "",
            _markdown_table(
                summary_df,
                [
                    ("Recall 0.5", "Recall_0.5_Mean"),
                    ("Recall Tuned", "Recall_Tuned_Mean"),
                    ("Spec 0.5", "Specificity_0.5_Mean"),
                    ("Spec Tuned", "Specificity_Tuned_Mean"),
                    ("Δ Spec", "Delta_Specificity"),
                    ("Precision Tuned", "Precision_Tuned_Mean"),
                ],
            ),
            "",
            "## Threshold Stability",
            "",
            _markdown_table(
                summary_df,
                [
                    ("Threshold Mean", "Threshold_Mean"),
                    ("Median", "Threshold_Median"),
                    ("Std", "Threshold_Std"),
                    ("Min", "Threshold_Min"),
                    ("Max", "Threshold_Max"),
                    ("Instability", "Threshold_Instability_Flag"),
                    ("Recall Constraint SR", "Recall_Constraint_Success_Rate"),
                ],
            ),
            "",
        ])

    if not fold_df.empty:
        pr_auc_mean = float(fold_df["PR_AUC"].mean())
        sections.extend([
            f"_PR-AUC (threshold-independent) mean across folds: {_fmt(pr_auc_mean)}_",
            "",
        ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def save_paired_comparison_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def print_paired_comparison(
    summary_df: pd.DataFrame,
    sanity: Optional[dict] = None,
) -> None:
    """Compact terminal output for LogReg-L2 vs ExtraTrees paired comparison."""
    if summary_df.empty:
        print("No paired comparison results.")
        return

    rows_perf = [
        [
            str(row["Metric"]),
            _fmt(row["LogReg_Mean"]),
            _fmt(row["ExtraTrees_Mean"]),
            _fmt_delta(row["Mean_Delta"]),
        ]
        for _, row in summary_df.iterrows()
    ]
    _print_table(
        "PAIRED MODEL COMPARISON — BIOPSY / Dx INCLUDED",
        ["Metric", "LogReg-L2", "ExtraTrees", "Mean Δ"],
        rows_perf,
    )

    infer_metrics = summary_df[summary_df["Metric"].isin(["PR_AUC", "MCC"])]
    rows_inf = []
    for _, row in infer_metrics.iterrows():
        ci = f"[{_fmt(row['Bootstrap_CI_Lower'])}, {_fmt(row['Bootstrap_CI_Upper'])}]"
        rows_inf.append([
            str(row["Metric"]),
            str(int(row["LogReg_Wins"])),
            str(int(row["ExtraTrees_Wins"])),
            ci,
            _fmt(row["Wilcoxon_p"]),
            _fmt(row["Effect_Size"]),
        ])
    _print_table(
        "PAIRED INFERENCE",
        ["Metric", "LogReg Wins", "ET Wins", "95% CI Δ", "Wilcoxon p", "Effect Size"],
        rows_inf,
    )

    if sanity is not None:
        status = "PASSED" if sanity.get("passed") else "FAILED"
        print(f"\nBenchmark sanity check: {status}")
        if not sanity.get("passed"):
            print(f"  {sanity.get('message', '')}")
            for detail in sanity.get("details", []):
                if not detail.get("Passed"):
                    print(
                        f"  {detail['Model']} {detail['Metric']}: "
                        f"expected {_fmt(detail['Expected'])}, "
                        f"computed {_fmt(detail['Computed'])} "
                        f"(Δ {_fmt_delta(detail['Deviation'])})"
                    )


def write_paired_comparison_report(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    sanity: Optional[dict] = None,
    config=None,
    fast: bool = False,
    paths: Optional[dict[str, Path]] = None,
) -> Path:
    """Write biopsy_logreg_vs_extratrees_paired_report.md."""
    paths = paths or paired_comparison_paths(fast)
    report_path = paths["report"]

    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5
    n_folds = len(fold_df)

    sections = [
        "# LogReg-L2 vs ExtraTrees — Paired CV Comparison",
        "",
        "## Experimental Setup",
        "",
        "Target: Biopsy",
        "Primary scenario: Dx Included",
        f"Outer CV: {cv_splits}x{cv_repeats} RepeatedStratifiedKFold",
        "Decision threshold: 0.50",
        "",
        "Models:",
        "- LogReg-L2",
        "- ExtraTrees",
        "",
    ]

    if not summary_df.empty:
        sections.extend([
            "## Mean Performance",
            "",
            "| Metric | LogReg-L2 | ExtraTrees | Delta |",
            "| --- | --- | --- | --- |",
        ])
        for _, row in summary_df.iterrows():
            sections.append(
                f"| {row['Metric']} | {_fmt(row['LogReg_Mean'])} | "
                f"{_fmt(row['ExtraTrees_Mean'])} | {_fmt_delta(row['Mean_Delta'])} |"
            )
        sections.append("")

    if not fold_df.empty:
        sections.extend([
            "## Fold-Level Paired Differences",
            "",
            f"_{n_folds} outer folds; Delta = LogReg-L2 − ExtraTrees._",
            "",
            "| Repeat | Fold | Fold_ID | Δ PR-AUC | Δ MCC | Δ Recall | Δ Specificity |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ])
        for _, row in fold_df.iterrows():
            sections.append(
                f"| {int(row['Repeat'])} | {int(row['Fold'])} | {int(row['Fold_ID'])} | "
                f"{_fmt_delta(row['Delta_PR_AUC'])} | {_fmt_delta(row['Delta_MCC'])} | "
                f"{_fmt_delta(row['Delta_Recall'])} | {_fmt_delta(row['Delta_Specificity'])} |"
            )
        sections.append("")

    for metric in ("PR_AUC", "MCC"):
        row = summary_df.loc[summary_df["Metric"] == metric]
        if row.empty:
            continue
        r = row.iloc[0]
        sections.extend([
            f"## {metric.replace('_', '-')} Comparison",
            "",
            f"Mean difference: {_fmt_delta(r['Mean_Delta'])}",
            f"95% bootstrap CI: [{_fmt(r['Bootstrap_CI_Lower'])}, {_fmt(r['Bootstrap_CI_Upper'])}]",
            f"Wilcoxon statistic: {_fmt(r['Wilcoxon_Stat'])}",
            f"Wilcoxon p-value: {_fmt(r['Wilcoxon_p'])}",
            f"Effect size (rank-biserial): {_fmt(r['Effect_Size'])} ({r['Effect_Size_Label']})",
            f"LogReg fold wins: {int(r['LogReg_Wins'])}/{n_folds}",
            f"ExtraTrees fold wins: {int(r['ExtraTrees_Wins'])}/{n_folds}",
            f"Ties: {int(r['Ties'])}",
            "",
        ])

    if not summary_df.empty:
        recall_row = summary_df.loc[summary_df["Metric"] == "Recall"].iloc[0]
        spec_row = summary_df.loc[summary_df["Metric"] == "Specificity"].iloc[0]
        sections.extend([
            "## Recall–Specificity Trade-off",
            "",
            "| | LogReg-L2 | ExtraTrees | Delta |",
            "| --- | --- | --- | --- |",
            f"| Recall | {_fmt(recall_row['LogReg_Mean'])} | "
            f"{_fmt(recall_row['ExtraTrees_Mean'])} | {_fmt_delta(recall_row['Mean_Delta'])} |",
            f"| Specificity | {_fmt(spec_row['LogReg_Mean'])} | "
            f"{_fmt(spec_row['ExtraTrees_Mean'])} | {_fmt_delta(spec_row['Mean_Delta'])} |",
            "",
        ])

    sections.extend([
        "## Methodological Limitation",
        "",
        "> Fold-level observations from repeated cross-validation are not fully independent "
        "because training sets overlap. Therefore, paired significance tests are treated as "
        "supportive rather than definitive evidence.",
        "",
        "Repeated CV folds are not fully statistically independent because training sets overlap.",
        "Statistical tests are interpreted as supporting evidence only.",
        "",
    ])

    if sanity is not None:
        sections.extend([
            "## Benchmark Sanity Check",
            "",
            f"Status: {'PASSED' if sanity.get('passed') else 'FAILED'}",
            "",
        ])
        if sanity.get("details"):
            sections.extend([
                "| Model | Metric | Expected | Computed | Deviation |",
                "| --- | --- | --- | --- | --- |",
            ])
            for d in sanity["details"]:
                sections.append(
                    f"| {d['Model']} | {d['Metric']} | {_fmt(d['Expected'])} | "
                    f"{_fmt(d['Computed'])} | {_fmt_delta(d['Deviation'])} |"
                )
            sections.append("")

    sections.extend([
        "## Decision Support",
        "",
        "Objective metric comparison only.",
        "Do not automatically declare a final model.",
        "",
        "Consider:",
        "- PR-AUC advantage",
        "- MCC advantage",
        "- Recall advantage",
        "- Specificity advantage",
        "- F1 advantage",
        "- Fold-win counts",
        "- Bootstrap confidence intervals",
        "- Effect size",
        "- Wilcoxon test result",
        "",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def save_optuna_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def print_logreg_optuna_summary(
    comparison_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    verdict: str,
    n_trials: int,
    config=None,
) -> None:
    """Compact terminal output for nested Optuna HPO."""
    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5
    inner_splits = getattr(config, "inner_cv_n_splits", 5) if config else 5

    print(
        f"\nOuter CV: {cv_splits}x{cv_repeats} | Inner CV: {inner_splits}-fold | "
        f"Trials / outer fold: {n_trials} | Objective: PR-AUC"
    )

    if comparison_df.empty:
        print("No optimization comparison results.")
        return

    display_metrics = [
        "PR_AUC",
        "MCC",
        "Recall",
        "Specificity",
        "Precision",
        "F1",
        "ROC_AUC",
    ]
    rows = []
    for metric in display_metrics:
        row = comparison_df.loc[comparison_df["Metric"] == metric]
        if row.empty:
            continue
        r = row.iloc[0]
        rows.append([
            metric.replace("_", "-"),
            _fmt(r["Untuned_Mean"]),
            _fmt(r["Tuned_Mean"]),
            _fmt_delta(r["Mean_Delta"]),
        ])

    _print_table(
        "LOGREG-L2 — NESTED OPTUNA HPO",
        ["", "Untuned", "Tuned", "Delta"],
        rows,
    )

    median_row = stability_df.loc[stability_df["Statistic"] == "median"]
    min_row = stability_df.loc[stability_df["Statistic"] == "min"]
    max_row = stability_df.loc[stability_df["Statistic"] == "max"]
    geo_row = stability_df.loc[stability_df["Statistic"] == "geometric_mean"]

    if not median_row.empty:
        print(f"\nBest C median: {_fmt(median_row['Best_C'].iloc[0], decimals=6)}")
    if not min_row.empty and not max_row.empty:
        print(
            f"Best C range: [{_fmt(min_row['Best_C'].iloc[0], decimals=6)}, "
            f"{_fmt(max_row['Best_C'].iloc[0], decimals=6)}]"
        )
    if not geo_row.empty:
        print(f"Best C geometric mean: {_fmt(geo_row['Best_C'].iloc[0], decimals=6)}")

    print(f"\nOptimization verdict: {verdict}")


def write_logreg_optuna_report(
    outer_fold_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    verdict: str,
    sanity: Optional[dict] = None,
    config=None,
    n_trials: int = 50,
    paths: Optional[dict[str, Path]] = None,
) -> Path:
    """Write logreg_l2_optuna_report.md."""
    from .logreg_optuna import (
        C_MAX,
        C_MIN,
        CLASSIFICATION_THRESHOLD,
        UNTUNED_C,
        optimization_paths,
    )

    paths = paths or optimization_paths()
    report_path = paths["report"]

    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5
    inner_splits = getattr(config, "inner_cv_n_splits", 5) if config else 5
    n_folds = len(outer_fold_df)

    pr_row = comparison_df.loc[comparison_df["Metric"] == "PR_AUC"]
    mcc_row = comparison_df.loc[comparison_df["Metric"] == "MCC"]
    recall_row = comparison_df.loc[comparison_df["Metric"] == "Recall"]

    pr_delta = float(pr_row["Mean_Delta"].iloc[0]) if not pr_row.empty else float("nan")
    mcc_delta = float(mcc_row["Mean_Delta"].iloc[0]) if not mcc_row.empty else float("nan")
    recall_delta = (
        float(recall_row["Mean_Delta"].iloc[0]) if not recall_row.empty else float("nan")
    )

    tuned_pr = float(pr_row["Tuned_Mean"].iloc[0]) if not pr_row.empty else float("nan")
    untuned_pr = float(pr_row["Untuned_Mean"].iloc[0]) if not pr_row.empty else float("nan")

    sections = [
        "# LogReg-L2 Nested Optuna Optimization",
        "",
        "## Experimental Context",
        "",
        "Target: Biopsy (positive class = 1)",
        "Primary scenario: Dx Included",
        "Primary model: LogReg-L2 (`class_weight='balanced'`, L2 penalty, default solver)",
        f"Untuned regularization: C={UNTUNED_C}",
        f"Decision threshold: {CLASSIFICATION_THRESHOLD} (fixed — no threshold tuning)",
        "No SMOTE/ADASYN; domain-aware fold-safe preprocessing preserved",
        "Predictors exclude Hinselmann, Schiller, Citology (leakage columns)",
        f"Outer CV: RepeatedStratifiedKFold(n_splits={cv_splits}, "
        f"n_repeats={cv_repeats}, random_state=42) → {n_folds} folds",
        f"Inner CV: StratifiedKFold(n_splits={inner_splits}, shuffle=True, "
        "deterministic seed per outer fold)",
        f"Optuna: TPESampler, {n_trials} trials per outer fold, maximize mean inner PR-AUC",
        "",
        "## Search Space",
        "",
        "Single hyperparameter optimized:",
        "",
        f"- `C`: log-uniform [{C_MIN}, {C_MAX}]",
        "",
        "Fixed (not optimized): penalty, solver, class_weight, threshold",
        "",
        "## Leakage-Safe Nested CV Design",
        "",
        "For each outer fold:",
        "",
        "1. Outer train → Optuna inner CV (preprocessing fit on inner train only)",
        "2. Select best C by mean inner PR-AUC",
        "3. Refit preprocessing + model on full outer train",
        "4. Evaluate on outer validation (never used during Optuna)",
        "",
        "Preprocessing statistics (imputation, scaling, VarianceThreshold) are learned "
        "only on the relevant training fold at every inner and outer stage.",
        "",
        "> **Repeated CV note:** The same observation may appear in outer validation "
        "in multiple repeats. OOF predictions therefore may contain multiple rows per "
        "`Original_Row_Index` across different repeats.",
        "",
        "## Tuned Outer-CV Performance",
        "",
    ]

    if not outer_fold_df.empty:
        sections.extend([
            "| Metric | Mean | Std |",
            "| --- | --- | --- |",
            f"| PR-AUC | {_fmt(outer_fold_df['Outer_PR_AUC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_PR_AUC'].std())} |",
            f"| MCC | {_fmt(outer_fold_df['Outer_MCC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_MCC'].std())} |",
            f"| Recall | {_fmt(outer_fold_df['Outer_Recall'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_Recall'].std())} |",
            f"| Specificity | {_fmt(outer_fold_df['Outer_Specificity'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_Specificity'].std())} |",
            f"| ROC-AUC | {_fmt(outer_fold_df['Outer_ROC_AUC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_ROC_AUC'].std())} |",
            "",
        ])

    sections.extend([
        "## Untuned vs Tuned Comparison",
        "",
        "Paired comparison on identical outer Fold_IDs. Untuned fold records sourced "
        "from `biopsy_logreg_vs_extratrees_paired_folds.csv` where available; "
        "supplemented for Precision / Balanced Accuracy when needed.",
        "",
        "> Repeated CV folds are not fully independent; p-values are supportive only.",
        "",
    ])

    if not comparison_df.empty:
        sections.extend([
            "| Metric | Untuned Mean | Tuned Mean | Mean Δ | Untuned Std | Tuned Std |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for _, row in comparison_df.iterrows():
            sections.append(
                f"| {row['Metric'].replace('_', '-')} | {_fmt(row['Untuned_Mean'])} | "
                f"{_fmt(row['Tuned_Mean'])} | {_fmt_delta(row['Mean_Delta'])} | "
                f"{_fmt(row['Untuned_Std'])} | {_fmt(row['Tuned_Std'])} |"
            )
        sections.append("")

        for metric in ("PR_AUC", "MCC", "Recall"):
            row = comparison_df.loc[comparison_df["Metric"] == metric]
            if row.empty:
                continue
            r = row.iloc[0]
            sections.extend([
                f"### {metric.replace('_', '-')} Paired Inference",
                "",
                f"Tuned − Untuned mean delta: {_fmt_delta(r['Mean_Delta'])}",
                f"Tuned wins / Untuned wins / Ties: "
                f"{int(r['Tuned_Wins'])} / {int(r['Untuned_Wins'])} / {int(r['Ties'])}",
                f"95% bootstrap CI: [{_fmt(r['Bootstrap_CI_Lower'])}, "
                f"{_fmt(r['Bootstrap_CI_Upper'])}]",
                f"Wilcoxon p: {_fmt(r['Wilcoxon_p'])} | Effect size: "
                f"{_fmt(r['Effect_Size'])} ({r['Effect_Size_Label']})",
                "",
            ])

    sections.extend([
        "## Best C Stability",
        "",
    ])

    if not stability_df.empty:
        sections.extend([
            "| Statistic | Best C |",
            "| --- | --- |",
        ])
        for _, row in stability_df.iterrows():
            sections.append(
                f"| {row['Statistic']} | {_fmt(row['Best_C'], decimals=6)} |"
            )
        sections.append("")

    if not outer_fold_df.empty:
        sections.extend([
            "### Per-Fold Best C",
            "",
            "| Fold_ID | Repeat | Fold | Best C | Inner PR-AUC | Outer PR-AUC |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for _, row in outer_fold_df.iterrows():
            sections.append(
                f"| {int(row['Fold_ID'])} | {int(row['Repeat'])} | {int(row['Fold'])} | "
                f"{_fmt(row['Best_C'], decimals=6)} | {_fmt(row['Best_Inner_PR_AUC'])} | "
                f"{_fmt(row['Outer_PR_AUC'])} |"
            )
        sections.append("")

    n_complete = int((trials_df["Trial_State"] == "COMPLETE").sum()) if not trials_df.empty else 0
    sections.extend([
        "## Trial Summary",
        "",
        f"Total trials recorded: {len(trials_df)} ({n_complete} complete)",
        f"Trials per outer fold: {n_trials}",
        "",
        "## Generalization Assessment",
        "",
        f"Optimization verdict (based on **outer** validation PR-AUC): **{verdict}**",
        "",
        f"- Outer PR-AUC: untuned {_fmt(untuned_pr)} → tuned {_fmt(tuned_pr)} "
        f"(Δ {_fmt_delta(pr_delta)})",
        f"- Outer MCC delta: {_fmt_delta(mcc_delta)}",
        f"- Outer Recall delta: {_fmt_delta(recall_delta)}",
        "",
        "Inner Optuna best_value reflects inner-CV PR-AUC only; outer validation "
        "is the primary criterion for generalization.",
        "",
        "## Limitations",
        "",
        "- Repeated CV induces dependent fold observations",
        "- Single hyperparameter (C) search; other LogReg settings fixed",
        "- Class imbalance handled via `class_weight='balanced'` only",
        "- Threshold fixed at 0.50",
        "- Same patients may appear in validation across repeats",
        "",
        "## Conclusion",
        "",
    ])

    improved_pr = pr_delta > 0.003
    outer_seen = pr_delta > 0
    mcc_ok = mcc_delta >= -0.01
    recall_ok = recall_delta >= -0.03
    c_std = (
        float(stability_df.loc[stability_df["Statistic"] == "std", "Best_C"].iloc[0])
        if not stability_df.empty
        else float("nan")
    )
    c_median = (
        float(stability_df.loc[stability_df["Statistic"] == "median", "Best_C"].iloc[0])
        if not stability_df.empty
        else float("nan")
    )
    stable_c = np.isfinite(c_std) and c_std < 1.0

    sections.extend([
        f"1. **Did Optuna improve LogReg-L2 PR-AUC?** "
        f"{'Yes — modest/clear outer gain' if improved_pr else 'No meaningful outer PR-AUC gain'}.",
        f"2. **Was improvement visible on outer folds?** "
        f"{'Yes' if outer_seen else 'No'} (mean outer Δ PR-AUC = {_fmt_delta(pr_delta)}).",
        f"3. **MCC and Recall:** MCC Δ = {_fmt_delta(mcc_delta)}; "
        f"Recall Δ = {_fmt_delta(recall_delta)}.",
        f"4. **Best C stability:** median C = {_fmt(c_median, decimals=6)}, "
        f"std = {_fmt(c_std, decimals=6)} — "
        f"{'relatively stable' if stable_c else 'high fold-to-fold variability'}.",
        f"5. **Primary model decision:** "
        f"{'Tuning strengthens the LogReg-L2 choice' if verdict in {'CLEAR IMPROVEMENT', 'MODEST IMPROVEMENT'} and mcc_ok and recall_ok else 'Untuned LogReg-L2 remains adequate; tuning does not materially change the primary model decision'}.",
        "",
    ])

    if sanity is not None:
        sections.extend([
            "### Untuned Benchmark Sanity Check",
            "",
            f"Status: {'PASSED' if sanity.get('passed') else 'FAILED'}",
            "",
        ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def save_flaml_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=f"%.{METRIC_DECIMALS}f")
    return path


def print_flaml_challenger_summary(
    paired_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    verdict: str,
    *,
    time_budget: int,
    config=None,
    estimator_list: Optional[list[str]] = None,
) -> None:
    """Terminal summary for FLAML AutoML challenger experiment."""
    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5

    print("\nFLAML AUTOML CHALLENGER")
    print("Target: Biopsy | Scenario: Dx Included")
    print(f"Outer CV: {cv_splits}x{cv_repeats} | Internal CV: 5-fold")
    print("Primary Objective: PR-AUC | Threshold: 0.50")
    print(f"Time Budget / Fold: {time_budget} sec")
    if estimator_list:
        print(f"Estimator search space: {', '.join(estimator_list)}")

    if paired_df.empty:
        print("No paired comparison results.")
        return

    display_metrics = [
        "PR_AUC",
        "MCC",
        "Recall",
        "Specificity",
        "Precision",
        "F1",
        "ROC_AUC",
    ]
    rows = []
    for metric in display_metrics:
        row = paired_df.loc[paired_df["Metric"] == metric]
        if row.empty:
            continue
        r = row.iloc[0]
        rows.append([
            metric.replace("_", "-"),
            _fmt(r["LogReg_Mean"]),
            _fmt(r["FLAML_Mean"]),
            _fmt_delta(r["Mean_Delta"]),
        ])

    _print_table(
        "FLAML AUTOML CHALLENGER — vs Untuned LogReg-L2",
        ["", "LogReg", "FLAML", "Delta"],
        rows,
    )

    if not frequency_df.empty:
        print("\nFLAML estimator selections:")
        n_total = int(frequency_df["N_Selected"].sum())
        for _, row in frequency_df.iterrows():
            est = row["Estimator"]
            n_sel = int(row["N_Selected"])
            print(f"  {est}: {n_sel}/{n_total}")

        top = frequency_df.iloc[0]
        print(f"\nBest overall challenger family: {top['Estimator']}")

    pr_row = paired_df.loc[paired_df["Metric"] == "PR_AUC"]
    if not pr_row.empty:
        r = pr_row.iloc[0]
        print(
            f"\nPR-AUC paired wins — LogReg: {int(r['LogReg_Wins'])} | "
            f"FLAML: {int(r['FLAML_Wins'])} | Ties: {int(r['Ties'])}"
        )

    print(f"\nAutoML verdict: {verdict}")


def write_flaml_report(
    outer_fold_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    verdict: str,
    *,
    sanity: Optional[dict] = None,
    config=None,
    time_budget: int = 300,
    fast: bool = False,
    estimator_list: Optional[list[str]] = None,
    paths: Optional[dict[str, Path]] = None,
) -> Path:
    """Write flaml_report.md."""
    from .flaml_challenger import CLASSIFICATION_THRESHOLD, flaml_paths

    paths = paths or flaml_paths()
    report_path = paths["report"]

    cv_splits = getattr(config, "cv_n_splits", 5) if config else 5
    cv_repeats = getattr(config, "cv_n_repeats", 5) if config else 5
    n_folds = len(outer_fold_df)
    estimators = estimator_list or []

    sections = [
        "# FLAML AutoML Challenger Experiment",
        "",
        "## Experimental Context",
        "",
        "Target: Biopsy (positive class = 1)",
        "Primary scenario: Dx Included",
        "Primary model remains: Untuned LogReg-L2 (C=0.01) — FLAML is a challenger only",
        f"Decision threshold: {CLASSIFICATION_THRESHOLD} (fixed — no threshold tuning)",
        "No SMOTE/ADASYN; domain-aware fold-safe preprocessing preserved",
        "Predictors exclude Hinselmann, Schiller, Citology (leakage columns)",
        f"Outer CV: RepeatedStratifiedKFold(n_splits={cv_splits}, "
        f"n_repeats={cv_repeats}, random_state=42) → {n_folds} folds",
        "Inner CV (FLAML): 5-fold stratified with preprocessing fit on inner train only",
        f"FLAML time budget: {time_budget} sec per outer fold",
        f"Mode: {'fast (sanity/dev)' if fast else 'production (5×5)'}",
        f"Estimator families: {', '.join(estimators) if estimators else 'n/a'}",
        "",
        "## Leakage-Safe Methodology",
        "",
        "FLAML's built-in preprocessing is **not** used. Instead:",
        "",
        "1. Outer train raw DataFrame is passed to FLAML as row-index features",
        "2. Custom fold-safe FLAML estimators apply `CervicalPreprocessor` inside each "
        "inner-CV training split (`fit` on inner train only; `predict_proba` transforms inner val)",
        "3. FLAML selects model/hyperparameters using mean inner PR-AUC (custom metric: 1 − AP)",
        "4. Best config is refit on full outer train with fold-safe preprocessing",
        "5. Final metrics computed on outer validation (never seen during search)",
        "",
        "> **Repeated CV note:** The same observation may appear in outer validation "
        "in multiple repeats. OOF predictions may contain multiple rows per "
        "`Original_Row_Index`.",
        "",
        "> **Statistical note:** Repeated CV folds are not fully independent; "
        "Wilcoxon p-values are supportive only, not definitive proof.",
        "",
        "## FLAML Outer-CV Performance",
        "",
    ]

    if not outer_fold_df.empty:
        sections.extend([
            "| Metric | Mean | Std |",
            "| --- | --- | --- |",
            f"| PR-AUC | {_fmt(outer_fold_df['Outer_PR_AUC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_PR_AUC'].std())} |",
            f"| MCC | {_fmt(outer_fold_df['Outer_MCC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_MCC'].std())} |",
            f"| Recall | {_fmt(outer_fold_df['Outer_Recall'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_Recall'].std())} |",
            f"| Specificity | {_fmt(outer_fold_df['Outer_Specificity'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_Specificity'].std())} |",
            f"| ROC-AUC | {_fmt(outer_fold_df['Outer_ROC_AUC'].mean())} | "
            f"{_fmt(outer_fold_df['Outer_ROC_AUC'].std())} |",
            "",
        ])

    sections.extend([
        "## Model Selection Frequency",
        "",
    ])
    if not frequency_df.empty:
        sections.extend([
            "| Estimator | N Selected | Selection Rate | Mean Outer PR-AUC |",
            "| --- | --- | --- | --- |",
        ])
        for _, row in frequency_df.iterrows():
            sections.append(
                f"| {row['Estimator']} | {int(row['N_Selected'])} | "
                f"{_fmt(row['Selection_Rate'])} | "
                f"{_fmt(row['Mean_Outer_PR_AUC_when_selected'])} |"
            )
        top_rate = float(frequency_df.iloc[0]["Selection_Rate"])
        if top_rate < 0.5:
            sections.extend([
                "",
                "> **Instability note:** No single estimator family was selected in "
                "≥50% of outer folds.",
            ])
        sections.append("")

    sections.extend([
        "## Comparison Summary (Untuned LogReg vs Optuna vs FLAML)",
        "",
    ])
    if not comparison_df.empty:
        cols = [c for c in comparison_df.columns if c != "Model"]
        header = "| Model | " + " | ".join(c.replace("_", "-") for c in cols) + " |"
        sep = "| --- | " + " | ".join("---" for _ in cols) + " |"
        sections.extend([header, sep])
        for _, row in comparison_df.iterrows():
            vals = " | ".join(_fmt(row[c]) for c in cols)
            sections.append(f"| {row['Model']} | {vals} |")
        sections.append("")

    sections.extend([
        "## Paired FLAML vs Untuned LogReg (identical Fold_IDs)",
        "",
    ])
    if not paired_df.empty:
        sections.extend([
            "| Metric | LogReg Mean | FLAML Mean | Mean Δ | FLAML Wins | LogReg Wins |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for _, row in paired_df.iterrows():
            sections.append(
                f"| {row['Metric'].replace('_', '-')} | {_fmt(row['LogReg_Mean'])} | "
                f"{_fmt(row['FLAML_Mean'])} | {_fmt_delta(row['Mean_Delta'])} | "
                f"{int(row['FLAML_Wins'])} | {int(row['LogReg_Wins'])} |"
            )
        sections.append("")

        for metric in ("PR_AUC", "MCC", "Recall"):
            row = paired_df.loc[paired_df["Metric"] == metric]
            if row.empty:
                continue
            r = row.iloc[0]
            sections.extend([
                f"### {metric.replace('_', '-')} Paired Inference",
                "",
                f"FLAML − LogReg mean delta: {_fmt_delta(r['Mean_Delta'])}",
                f"Median delta: {_fmt_delta(r['Median_Delta'])}",
                f"FLAML wins / LogReg wins / Ties: "
                f"{int(r['FLAML_Wins'])} / {int(r['LogReg_Wins'])} / {int(r['Ties'])}",
                f"95% bootstrap CI: [{_fmt(r['Bootstrap_CI_Lower'])}, "
                f"{_fmt(r['Bootstrap_CI_Upper'])}]",
                f"Wilcoxon p: {_fmt(r['Wilcoxon_p'])} | Effect size: "
                f"{_fmt(r['Effect_Size'])} ({r['Effect_Size_Label']})",
                "",
            ])

    sections.extend([
        "## Class Imbalance Handling",
        "",
        "No SMOTE, ADASYN, or random oversampling.",
        "Tree/boosting models may optimize `scale_pos_weight` / `class_weight` "
        "via FLAML search space (fold-specific ratio from inner train).",
        "",
        "## Success Criteria",
        "",
        f"**AutoML verdict (outer PR-AUC): {verdict}**",
        "",
        "Primary question: Does FLAML improve unseen outer-fold PR-AUC vs LogReg-L2?",
        "Internal FLAML best score is **not** the final performance criterion.",
        "",
        "## Primary Model Decision",
        "",
        "FLAML does **not** automatically replace LogReg-L2 as primary model.",
        "Re-evaluation requires: higher outer PR-AUC, reasonable stability, "
        "acceptable secondary metrics, and verified leakage safety.",
        "",
    ])

    if sanity is not None:
        sections.extend([
            "### Untuned LogReg Benchmark Sanity Check",
            "",
            f"Status: {'PASSED' if sanity.get('passed') else 'FAILED'}",
            "",
        ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path
