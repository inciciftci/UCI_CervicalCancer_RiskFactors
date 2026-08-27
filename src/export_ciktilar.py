"""Sunum/rapor icin mevcut results/ dosyalarindan PNG cikti paketi uretir."""

from __future__ import annotations

import shutil
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .explainability import (
    build_dx_feature_report,
    build_missingness_report,
    save_dependence_plots,
    save_shap_bar_plot,
    save_shap_beeswarm,
)
from .reporting import prepare_results_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
CIKTILAR = PROJECT_ROOT / "ciktilar"

FINALISTS = ("LogReg-L2", "ExtraTrees", "Stacking")
DPI = 200
TABLE_FONT = 9
TITLE_FONT = 12

DEPENDENCE_FEATURES = (
    "Hormonal_Contraceptives_years",
    "Num_of_pregnancies",
    "Smokes_years",
)


@dataclass
class ManifestEntry:
    dosya: str
    aciklama: str
    kaynak: str
    basarili: bool = True


@dataclass
class ExportManifest:
    entries: list[ManifestEntry] = field(default_factory=list)
    section_counts: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add(
        self,
        rel_path: str,
        aciklama: str,
        kaynak: str,
        basarili: bool = True,
    ) -> None:
        self.entries.append(
            ManifestEntry(
                dosya=rel_path,
                aciklama=aciklama,
                kaynak=kaynak,
                basarili=basarili,
            )
        )

    def set_section(self, section: str, ok: int, total: int) -> None:
        self.section_counts[section] = (ok, total)


def _ensure_dirs() -> None:
    for sub in ("benchmark", "shap", "optuna_logreg", "flaml", "final_ozet"):
        (CIKTILAR / sub).mkdir(parents=True, exist_ok=True)


def _fmt(val, decimals: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{decimals}f}"


def save_table_png(
    df: pd.DataFrame,
    path: Path,
    title: str,
    *,
    figsize: Optional[tuple[float, float]] = None,
    fontsize: int = TABLE_FONT,
    max_rows: Optional[int] = None,
) -> bool:
    if df is None or df.empty:
        return False

    view = df.copy()
    if max_rows is not None:
        view = view.head(max_rows)

    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: _fmt(x))

    nrows, ncols = view.shape
    if figsize is None:
        figsize = (min(2.0 + ncols * 1.5, 26.0), min(1.8 + nrows * 0.42, 32.0))

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    tbl = ax.table(
        cellText=view.astype(str).values,
        colLabels=[str(c) for c in view.columns],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.35)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F2F2F2")

    ax.set_title(title, fontsize=TITLE_FONT, pad=18, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _wrap_cell_text(text: str, width: int) -> str:
    if width <= 0:
        return str(text)
    wrapped = textwrap.wrap(
        str(text),
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join(wrapped) if wrapped else str(text)


def _table_line_count(text: str) -> int:
    return max(1, str(text).count("\n") + 1)


def _detect_table_overflow(fig, ax, tbl) -> list[str]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer)
    margin = 3.0
    issues: list[str] = []
    for (row, col), cell in tbl.get_celld().items():
        cell_bbox = cell.get_window_extent(renderer)
        if cell_bbox.x0 < ax_bbox.x0 - margin:
            issues.append(f"row={row} col={col}: left edge clip")
        if cell_bbox.x1 > ax_bbox.x1 + margin:
            issues.append(f"row={row} col={col}: right edge clip")
        if cell_bbox.y0 < ax_bbox.y0 - margin:
            issues.append(f"row={row} col={col}: bottom edge clip")
        if cell_bbox.y1 > ax_bbox.y1 + margin:
            issues.append(f"row={row} col={col}: top edge clip")
    return issues


def save_wrapped_table_png(
    df: pd.DataFrame,
    path: Path,
    title: str,
    *,
    wrap_cols: Optional[dict[str, int]] = None,
    col_width_ratios: Optional[list[float]] = None,
    figsize: Optional[tuple[float, float]] = None,
    fontsize: int = 10,
    dpi: int = DPI,
    pad_inches: float = 0.5,
    title_pad: float = 28,
    row_height_scale: float = 0.42,
    align_left_cols: Optional[set[str]] = None,
) -> tuple[bool, dict]:
    """
    Tablo PNG — uzun metinler icin wrap, kolon genisligi ve dinamik satir yuksekligi.

    Returns (success, metadata) where metadata includes figsize, pixel_size, overflow.
    """
    meta: dict = {
        "figsize": figsize,
        "pixel_size": None,
        "overflow": [],
        "path": str(path),
    }
    if df is None or df.empty:
        return False, meta

    wrap_cols = wrap_cols or {}
    align_left_cols = align_left_cols or set(wrap_cols.keys())
    view = df.copy()

    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: _fmt(x))
        if col in wrap_cols:
            view[col] = view[col].map(lambda x, w=wrap_cols[col]: _wrap_cell_text(x, w))

    nrows, ncols = view.shape
    if col_width_ratios is None:
        col_width_ratios = [1.0 / ncols] * ncols
    else:
        total = sum(col_width_ratios)
        col_width_ratios = [w / total for w in col_width_ratios]

    row_line_counts = [1]
    for _, row in view.iterrows():
        row_line_counts.append(
            max(_table_line_count(row[c]) for c in view.columns)
        )
    total_lines = sum(row_line_counts)

    if figsize is None:
        width = max(16.0, 6.0 + ncols * 3.5)
        height = max(4.0, 1.8 + total_lines * row_height_scale)
        figsize = (width, height)
    meta["figsize"] = figsize

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    tbl = ax.table(
        cellText=view.astype(str).values,
        colLabels=[str(c) for c in view.columns],
        loc="upper center",
        cellLoc="center",
        bbox=[0.0, 0.0, 1.0, 0.92],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    for (row, col_idx), cell in tbl.get_celld().items():
        if col_idx < len(col_width_ratios):
            cell.set_width(col_width_ratios[col_idx])
        line_count = row_line_counts[row] if row < len(row_line_counts) else 1
        cell.set_height(row_height_scale * line_count)
        col_name = view.columns[col_idx] if row > 0 else None
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", weight="bold", ha="center", va="center")
        else:
            if row % 2 == 0:
                cell.set_facecolor("#F2F2F2")
            ha = "left" if col_name in align_left_cols else "center"
            cell.set_text_props(ha=ha, va="center")

    ax.set_title(title, fontsize=TITLE_FONT, pad=title_pad, weight="bold", y=1.0)
    plt.subplots_adjust(top=0.88, bottom=0.03, left=0.02, right=0.98)

    overflow = _detect_table_overflow(fig, ax, tbl)
    meta["overflow"] = overflow

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="white",
    )
    plt.close()

    if path.exists():
        img = plt.imread(path)
        meta["pixel_size"] = (int(img.shape[1]), int(img.shape[0]))

    return path.exists(), meta


def save_sorted_bar(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    path: Path,
    title: str,
    xlabel: str,
    *,
    highlight: Optional[set[str]] = None,
    ascending: bool = True,
) -> bool:
    if df.empty or value_col not in df.columns or label_col not in df.columns:
        return False

    d = df.sort_values(value_col, ascending=ascending).copy()
    colors = []
    for label in d[label_col]:
        if highlight and str(label) in highlight:
            colors.append("#E07B39")
        else:
            colors.append("#4C72B0")

    height = max(5.0, 0.38 * len(d))
    plt.figure(figsize=(10, height))
    plt.barh(d[label_col].astype(str), d[value_col], color=colors)
    plt.xlabel(xlabel)
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_grouped_bar(
    labels: list[str],
    series: dict[str, list[float]],
    path: Path,
    title: str,
    ylabel: str,
) -> bool:
    if not labels or not series:
        return False

    x = np.arange(len(labels))
    n = len(series)
    width = 0.8 / n
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 6))
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, values, width, label=name, color=palette[i % len(palette)])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=TITLE_FONT, weight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_recall_specificity_chart(df: pd.DataFrame, path: Path) -> bool:
    if df.empty:
        return False

    order = []
    for model in FINALISTS:
        if model in df["Model"].values:
            order.append(model)
    for model in df["Model"]:
        if model not in order:
            order.append(model)

    sub = df.set_index("Model").loc[order].reset_index()
    x = np.arange(len(sub))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(sub) * 0.9), 6))
    ax.bar(x - width / 2, sub["Recall_Mean"], width, label="Recall", color="#4C72B0")
    ax.bar(x + width / 2, sub["Specificity_Mean"], width, label="Specificity", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["Model"], rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Benchmark — Recall vs Specificity (Finalists First)",
        fontsize=TITLE_FONT,
        weight="bold",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_delta_bar(
    df: pd.DataFrame,
    metric_col: str,
    delta_col: str,
    path: Path,
    title: str,
) -> bool:
    if df.empty:
        return False

    d = df.copy()
    d[metric_col] = d[metric_col].astype(str).str.replace("_", "-")
    colors = ["#55A868" if v >= 0 else "#C44E52" for v in d[delta_col]]

    plt.figure(figsize=(10, max(4, 0.5 * len(d))))
    plt.barh(d[metric_col], d[delta_col], color=colors)
    plt.axvline(0, color="gray", linewidth=0.8)
    plt.xlabel("Mean Delta")
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_wins_chart(
    labels: list[str],
    values: list[int],
    path: Path,
    title: str,
) -> bool:
    plt.figure(figsize=(7, 5))
    colors = ["#4C72B0", "#DD8452", "#AAAAAA"][: len(labels)]
    bars = plt.bar(labels, values, color=colors)
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            str(val),
            ha="center",
            va="bottom",
            fontsize=11,
            weight="bold",
        )
    plt.ylabel("Fold Wins")
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_verdict_summary(
    path: Path,
    title: str,
    lines: list[str],
) -> bool:
    fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(lines) + 1)))
    ax.axis("off")
    body = "\n".join(f"• {line}" for line in lines)
    ax.text(
        0.02,
        0.98,
        body,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F7F7F7", edgecolor="#CCCCCC"),
    )
    ax.set_title(title, fontsize=TITLE_FONT, weight="bold", pad=12)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def save_flow_diagram(path: Path) -> bool:
    steps = [
        "Benchmark\n(13 models)",
        "Finalist\nSelection",
        "Paired\nComparison",
        "SHAP\nExplainability",
        "Optuna\nLogReg HPO",
        "FLAML\nChallenger",
        "Final\nDecision",
    ]
    n = len(steps)
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for i, step in enumerate(steps):
        x = i + 0.5
        box = plt.Rectangle(
            (x - 0.38, 0.25),
            0.76,
            0.5,
            facecolor="#4472C4" if i in (0, 6) else "#5B9BD5",
            edgecolor="white",
            linewidth=2,
        )
        ax.add_patch(box)
        ax.text(x, 0.5, step, ha="center", va="center", color="white", fontsize=9, weight="bold")
        if i < n - 1:
            ax.annotate(
                "",
                xy=(x + 0.42, 0.5),
                xytext=(x + 0.58, 0.5),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.8),
            )

    ax.set_title(
        "Model Selection Pipeline Flow",
        fontsize=TITLE_FONT,
        weight="bold",
        pad=10,
    )
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _copy_or_skip(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst.exists()


def _save_dependence_feature(
    shap_records: pd.DataFrame,
    feature: str,
    path: Path,
) -> bool:
    sub = shap_records[shap_records["Feature"] == feature]
    if sub.empty:
        return False
    plt.figure(figsize=(7, 5))
    plt.scatter(sub["Feature_Value"], sub["SHAP_Value"], alpha=0.35, s=12, color="#4C72B0")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel(feature)
    plt.ylabel("SHAP value (toward Biopsy=1)")
    plt.title(f"LogReg-L2 OOF SHAP Dependence — {feature}", fontsize=11, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def export_benchmark(manifest: ExportManifest) -> int:
    section = "benchmark"
    ok = 0
    total = 7

    src = RESULTS / "biopsy_dx_included_results.csv"
    if not src.exists():
        manifest.set_section(section, 0, total)
        return 0

    bench = prepare_results_csv(pd.read_csv(src))
    out_dir = CIKTILAR / "benchmark"

    table_cols = [
        "Rank",
        "Model",
        "PR_AUC_Mean",
        "MCC_Mean",
        "Recall_Mean",
        "Specificity_Mean",
        "F1_Mean",
        "Accuracy_Mean",
        "ROC_AUC_Mean",
    ]
    table_df = bench[[c for c in table_cols if c in bench.columns]].rename(
        columns={
            "PR_AUC_Mean": "PR-AUC",
            "MCC_Mean": "MCC",
            "Recall_Mean": "Recall",
            "Specificity_Mean": "Specificity",
            "F1_Mean": "F1",
            "Accuracy_Mean": "Accuracy",
            "ROC_AUC_Mean": "ROC-AUC",
        }
    )

    outputs = [
        (
            out_dir / "benchmark_model_karsilastirma_tablosu.png",
            "13 model ana metrik karsilastirma tablosu",
            lambda p: save_table_png(
                table_df,
                p,
                "Benchmark — 13 Model Comparison (Dx Included)",
                figsize=(24, 14),
                fontsize=8,
            ),
        ),
        (
            out_dir / "benchmark_pr_auc_siralama_grafigi.png",
            "PR-AUC siralama bar chart",
            lambda p: save_sorted_bar(
                bench,
                "PR_AUC_Mean",
                "Model",
                p,
                "Benchmark — PR-AUC Ranking (Dx Included)",
                "PR-AUC (mean)",
                highlight=set(FINALISTS),
                ascending=True,
            ),
        ),
        (
            out_dir / "benchmark_mcc_siralama_grafigi.png",
            "MCC siralama bar chart",
            lambda p: save_sorted_bar(
                bench,
                "MCC_Mean",
                "Model",
                p,
                "Benchmark — MCC Ranking (Dx Included)",
                "MCC (mean)",
                highlight=set(FINALISTS),
                ascending=True,
            ),
        ),
        (
            out_dir / "benchmark_recall_specificity_karsilastirma.png",
            "Recall vs Specificity karsilastirma",
            lambda p: save_recall_specificity_chart(bench, p),
        ),
        (
            out_dir / "benchmark_finalist_ozeti.png",
            "Finalist modeller ozet tablosu",
            lambda p: save_table_png(
                bench[bench["Model"].isin(FINALISTS)][
                    ["Model", "PR_AUC_Mean", "MCC_Mean", "Recall_Mean", "Specificity_Mean", "F1_Mean"]
                ].rename(
                    columns={
                        "PR_AUC_Mean": "PR-AUC",
                        "MCC_Mean": "MCC",
                        "Recall_Mean": "Recall",
                        "Specificity_Mean": "Specificity",
                        "F1_Mean": "F1",
                    }
                ),
                p,
                "Benchmark — Finalist Summary (LogReg-L2, ExtraTrees, Stacking)",
            ),
        ),
    ]

    paired_src = RESULTS / "biopsy_logreg_vs_extratrees_paired_summary.csv"
    if paired_src.exists():
        paired = pd.read_csv(paired_src)
        display = paired[["Metric", "LogReg_Mean", "ExtraTrees_Mean", "Mean_Delta"]].copy()
        display["Metric"] = display["Metric"].str.replace("_", "-")
        display = display.rename(
            columns={
                "LogReg_Mean": "LogReg-L2",
                "ExtraTrees_Mean": "ExtraTrees",
                "Mean_Delta": "Delta",
            }
        )
        outputs.extend(
            [
                (
                    out_dir / "logreg_vs_extratrees_paired_karsilastirma_tablosu.png",
                    "LogReg vs ExtraTrees paired karsilastirma tablosu",
                    lambda p, d=display: save_table_png(
                        d,
                        p,
                        "Paired Comparison — LogReg-L2 vs ExtraTrees",
                    ),
                ),
                (
                    out_dir / "logreg_vs_extratrees_metric_delta_grafigi.png",
                    "LogReg vs ExtraTrees metric delta grafigi",
                    lambda p, d=paired: save_delta_bar(
                        d,
                        "Metric",
                        "Mean_Delta",
                        p,
                        "Paired Comparison — Mean Delta (LogReg-L2 − ExtraTrees)",
                    ),
                ),
            ]
        )
    else:
        total -= 2

    for path, desc, fn in outputs:
        success = fn(path)
        if success:
            ok += 1
        manifest.add(str(path.relative_to(CIKTILAR)), desc, str(src.relative_to(PROJECT_ROOT)), success)

    manifest.set_section(section, ok, total)
    return ok


def export_shap(manifest: ExportManifest) -> int:
    section = "shap"
    ok = 0
    total = 10
    out_dir = CIKTILAR / "shap"
    exp_dir = RESULTS / "explainability"

    shap_global_path = exp_dir / "logreg_l2_shap_global.csv"
    shap_records_path = exp_dir / "logreg_l2_shap_records.csv"

    if not shap_global_path.exists():
        manifest.set_section(section, 0, total)
        return 0

    shap_global = pd.read_csv(shap_global_path)
    shap_records = (
        pd.read_csv(shap_records_path) if shap_records_path.exists() else pd.DataFrame()
    )

    # Global importance
    dst = out_dir / "logreg_shap_global_importance.png"
    src_png = exp_dir / "logreg_l2_shap_global_importance.png"
    if _copy_or_skip(src_png, dst):
        success = True
    else:
        save_shap_bar_plot(shap_global, dst, top_n=15)
        success = dst.exists()
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "LogReg global SHAP importance",
        "results/explainability/logreg_l2_shap_global.csv",
        success,
    )

    # Beeswarm
    dst = out_dir / "logreg_shap_beeswarm.png"
    src_png = exp_dir / "logreg_l2_shap_beeswarm.png"
    if _copy_or_skip(src_png, dst):
        success = True
    elif not shap_records.empty:
        save_shap_beeswarm(shap_records, shap_global, dst, top_n=15)
        success = dst.exists()
    else:
        success = False
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "LogReg SHAP beeswarm plot",
        "results/explainability/logreg_l2_shap_records.csv",
        success,
    )

    # Dx feature table
    dx_report = build_dx_feature_report(shap_global)
    dst = out_dir / "logreg_dx_feature_katkisi_tablosu.png"
    success = save_table_png(
        dx_report,
        dst,
        "LogReg-L2 — Dx Feature SHAP Contribution",
    )
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "Dx feature katkisi tablosu",
        "results/explainability/logreg_l2_shap_global.csv",
        success,
    )

    # Missingness table
    miss_report = build_missingness_report(shap_global)
    dst = out_dir / "logreg_missingness_indicator_katkisi_tablosu.png"
    success = save_table_png(
        miss_report,
        dst,
        "LogReg-L2 — Missingness Indicator SHAP Contribution",
    )
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "Missingness indicator katkisi tablosu",
        "results/explainability/logreg_l2_shap_global.csv",
        success,
    )

    # False negative analysis
    fn_path = exp_dir / "logreg_l2_false_negative_shap.csv"
    if fn_path.exists():
        fn_df = pd.read_csv(fn_path).head(15)[
            ["Feature", "Mean_Abs_SHAP_TP", "Mean_Abs_SHAP_FN", "Difference"]
        ]
        dst = out_dir / "logreg_false_negative_analizi_tablosu.png"
        success = save_table_png(
            fn_df,
            dst,
            "LogReg-L2 — False Negative vs True Positive SHAP Analysis (Top 15)",
        )
    else:
        success = False
        dst = out_dir / "logreg_false_negative_analizi_tablosu.png"
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "False negative analizi tablosu",
        "results/explainability/logreg_l2_false_negative_shap.csv",
        success,
    )

    # SHAP vs coefficient
    svc_path = exp_dir / "logreg_l2_shap_vs_coefficients.csv"
    if svc_path.exists():
        svc_df = pd.read_csv(svc_path).head(15)
        dst = out_dir / "logreg_shap_vs_coefficient_tablosu.png"
        success = save_table_png(
            svc_df,
            dst,
            "LogReg-L2 — SHAP vs Coefficient Comparison (Top 15)",
            fontsize=8,
        )
    else:
        success = False
        dst = out_dir / "logreg_shap_vs_coefficient_tablosu.png"
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "SHAP vs coefficient tablosu",
        "results/explainability/logreg_l2_shap_vs_coefficients.csv",
        success,
    )

    # Coefficient stability
    stab_path = exp_dir / "logreg_l2_coefficient_stability.csv"
    if stab_path.exists():
        stab_df = pd.read_csv(stab_path).head(15)
        dst = out_dir / "logreg_coefficient_stability_tablosu.png"
        success = save_table_png(
            stab_df,
            dst,
            "LogReg-L2 — Coefficient Stability (Top 15)",
            fontsize=8,
        )
    else:
        success = False
        dst = out_dir / "logreg_coefficient_stability_tablosu.png"
    if success:
        ok += 1
    manifest.add(
        f"shap/{dst.name}",
        "Coefficient stability tablosu",
        "results/explainability/logreg_l2_coefficient_stability.csv",
        success,
    )

    # Dependence plots
    if not shap_records.empty:
        for feat in DEPENDENCE_FEATURES:
            safe_name = feat.lower()
            dst = out_dir / f"logreg_shap_dependence_{safe_name}.png"
            src_dep = exp_dir / f"logreg_l2_shap_dependence_{feat}.png"
            if _copy_or_skip(src_dep, dst):
                success = True
            else:
                success = _save_dependence_feature(shap_records, feat, dst)
            if success:
                ok += 1
            manifest.add(
                f"shap/{dst.name}",
                f"SHAP dependence plot — {feat}",
                "results/explainability/logreg_l2_shap_records.csv",
                success,
            )
    else:
        for feat in DEPENDENCE_FEATURES:
            dst = out_dir / f"logreg_shap_dependence_{feat.lower()}.png"
            manifest.add(
                f"shap/{dst.name}",
                f"SHAP dependence plot — {feat}",
                "results/explainability/logreg_l2_shap_records.csv",
                False,
            )

    manifest.set_section(section, ok, total)
    return ok


def export_optuna(manifest: ExportManifest) -> int:
    section = "optuna_logreg"
    ok = 0
    total = 5
    out_dir = CIKTILAR / "optuna_logreg"
    opt_dir = RESULTS / "optimization"

    comp_path = opt_dir / "logreg_l2_optuna_comparison.csv"
    if not comp_path.exists():
        manifest.set_section(section, 0, total)
        return 0

    comparison = pd.read_csv(comp_path)
    outer_path = opt_dir / "logreg_l2_optuna_outer_folds.csv"
    trials_path = opt_dir / "logreg_l2_optuna_trials.csv"

    display = comparison[
        ["Metric", "Untuned_Mean", "Tuned_Mean", "Mean_Delta"]
    ].copy()
    display["Metric"] = display["Metric"].str.replace("_", "-")

    outputs: list[tuple[Path, str, str, callable]] = [
        (
            out_dir / "optuna_logreg_untuned_vs_tuned_tablosu.png",
            "Untuned vs tuned karsilastirma tablosu",
            "results/optimization/logreg_l2_optuna_comparison.csv",
            lambda p: save_table_png(
                display.rename(
                    columns={
                        "Untuned_Mean": "Untuned",
                        "Tuned_Mean": "Tuned",
                        "Mean_Delta": "Delta",
                    }
                ),
                p,
                "Optuna LogReg-L2 — Untuned vs Tuned Comparison",
            ),
        ),
        (
            out_dir / "optuna_logreg_metric_karsilastirma_grafigi.png",
            "Ana metrikler untuned vs tuned grafigi",
            "results/optimization/logreg_l2_optuna_comparison.csv",
            lambda p: save_grouped_bar(
                display["Metric"].tolist()[:7],
                {
                    "Untuned": display["Untuned_Mean"].tolist()[:7],
                    "Tuned": display["Tuned_Mean"].tolist()[:7],
                },
                p,
                "Optuna LogReg-L2 — Metric Comparison",
                "Score (mean)",
            ),
        ),
    ]

    if outer_path.exists():
        outer = pd.read_csv(outer_path)

        def _best_c_hist(p: Path, o=outer) -> bool:
            plt.figure(figsize=(8, 5))
            plt.hist(o["Best_C"], bins=15, color="#4C72B0", edgecolor="white")
            plt.xlabel("Best C")
            plt.ylabel("Fold Count")
            plt.title("Optuna LogReg-L2 — Best C Distribution", weight="bold")
            plt.tight_layout()
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
            plt.close()
            return p.exists()

        outputs.append(
            (
                out_dir / "optuna_logreg_best_c_dagilimi.png",
                "Best C dagilimi histogram",
                "results/optimization/logreg_l2_optuna_outer_folds.csv",
                _best_c_hist,
            )
        )
    else:
        total -= 1

    if trials_path.exists():
        trials = pd.read_csv(trials_path)
        fold_means = (
            trials.groupby("Trial_Number")["Inner_PR_AUC"]
            .mean()
            .reset_index()
        )

        def _trial_history(p: Path, fm=fold_means) -> bool:
            plt.figure(figsize=(10, 5))
            plt.plot(fm["Trial_Number"], fm["Inner_PR_AUC"], color="#4C72B0", alpha=0.8)
            plt.xlabel("Trial Number (aggregated across folds)")
            plt.ylabel("Mean Inner PR-AUC")
            plt.title("Optuna LogReg-L2 — Trial History", weight="bold")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
            plt.close()
            return p.exists()

        outputs.append(
            (
                out_dir / "optuna_logreg_trial_gecmisi.png",
                "Optuna trial gecmisi",
                "results/optimization/logreg_l2_optuna_trials.csv",
                _trial_history,
            )
        )
    else:
        total -= 1

    pr_row = comparison.loc[comparison["Metric"] == "PR_AUC"].iloc[0]
    mcc_row = comparison.loc[comparison["Metric"] == "MCC"].iloc[0]
    recall_row = comparison.loc[comparison["Metric"] == "Recall"].iloc[0]

    verdict_lines = [
        f"PR-AUC: {_fmt(pr_row['Untuned_Mean'])} -> {_fmt(pr_row['Tuned_Mean'])} (delta {_fmt(pr_row['Mean_Delta'])})",
        f"MCC: {_fmt(mcc_row['Untuned_Mean'])} -> {_fmt(mcc_row['Tuned_Mean'])} (delta {_fmt(mcc_row['Mean_Delta'])})",
        f"Recall: {_fmt(recall_row['Untuned_Mean'])} -> {_fmt(recall_row['Tuned_Mean'])} (delta {_fmt(recall_row['Mean_Delta'])})",
        "PR-AUC decreased on outer validation",
        "MCC increased",
        "Recall unchanged",
        "VERDICT = PERFORMANCE DECREASE",
        "Tuned LogReg-L2 NOT retained as primary model",
    ]
    outputs.append(
        (
            out_dir / "optuna_logreg_verdict_ozeti.png",
            "Optuna verdict ozeti",
            "results/optimization/logreg_l2_optuna_comparison.csv",
            lambda p: save_verdict_summary(
                p,
                "Optuna LogReg-L2 — Optimization Verdict",
                verdict_lines,
            ),
        )
    )

    for path, desc, kaynak, fn in outputs:
        success = fn(path)
        if success:
            ok += 1
        manifest.add(str(path.relative_to(CIKTILAR)), desc, kaynak, success)

    manifest.set_section(section, ok, total)
    return ok


def export_flaml(manifest: ExportManifest) -> int:
    section = "flaml"
    ok = 0
    total = 6
    out_dir = CIKTILAR / "flaml"
    flaml_dir = RESULTS / "flaml"

    paired_path = flaml_dir / "flaml_paired_comparison.csv"
    if not paired_path.exists():
        manifest.set_section(section, 0, total)
        return 0

    paired = pd.read_csv(paired_path)
    freq_path = flaml_dir / "flaml_model_selection_frequency.csv"
    comp_path = flaml_dir / "flaml_vs_logreg_comparison.csv"
    configs_path = flaml_dir / "flaml_best_configs.csv"

    display = paired[["Metric", "LogReg_Mean", "FLAML_Mean", "Mean_Delta"]].copy()
    display["Metric"] = display["Metric"].str.replace("_", "-")

    outputs: list[tuple[Path, str, str, callable]] = [
        (
            out_dir / "flaml_vs_logreg_metric_karsilastirma.png",
            "FLAML vs LogReg ana metrik karsilastirma",
            "results/flaml/flaml_paired_comparison.csv",
            lambda p: save_grouped_bar(
                display["Metric"].tolist()[:7],
                {
                    "LogReg-L2": display["LogReg_Mean"].tolist()[:7],
                    "FLAML": display["FLAML_Mean"].tolist()[:7],
                },
                p,
                "FLAML vs Untuned LogReg-L2 — Metric Comparison",
                "Score (mean)",
            ),
        ),
    ]

    if freq_path.exists():
        freq = pd.read_csv(freq_path)

        def _freq_chart(p: Path, f=freq) -> bool:
            plt.figure(figsize=(8, 5))
            plt.bar(f["Estimator"], f["N_Selected"], color="#4C72B0")
            plt.xlabel("Estimator")
            plt.ylabel("Times Selected")
            plt.title("FLAML — Model Selection Frequency", weight="bold")
            plt.tight_layout()
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
            plt.close()
            return p.exists()

        outputs.append(
            (
                out_dir / "flaml_model_secim_sikligi.png",
                "FLAML model secim sikligi",
                "results/flaml/flaml_model_selection_frequency.csv",
                _freq_chart,
            )
        )
    else:
        total -= 1

    pr_row = paired.loc[paired["Metric"] == "PR_AUC"].iloc[0]
    outputs.append(
        (
            out_dir / "flaml_pr_auc_paired_wins.png",
            "PR-AUC paired fold wins",
            "results/flaml/flaml_paired_comparison.csv",
            lambda p, r=pr_row: save_wins_chart(
                ["LogReg-L2", "FLAML", "Tie"],
                [int(r["LogReg_Wins"]), int(r["FLAML_Wins"]), int(r["Ties"])],
                p,
                "FLAML vs LogReg-L2 — PR-AUC Paired Fold Wins",
            ),
        )
    )

    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        outputs.append(
            (
                out_dir / "flaml_performans_ozeti_tablosu.png",
                "FLAML performans ozeti tablosu",
                "results/flaml/flaml_vs_logreg_comparison.csv",
                lambda p, c=comp: save_table_png(
                    c,
                    p,
                    "FLAML Challenger — Performance Summary",
                    fontsize=8,
                ),
            )
        )
    else:
        total -= 1

    if configs_path.exists():
        configs = pd.read_csv(configs_path)
        est_counts = configs["Best_Estimator"].value_counts().reset_index()
        est_counts.columns = ["Estimator", "Count"]

        def _est_dist(p: Path, ec=est_counts) -> bool:
            plt.figure(figsize=(8, 5))
            plt.bar(ec["Estimator"], ec["Count"], color="#DD8452")
            plt.xlabel("Best Estimator")
            plt.ylabel("Outer Folds")
            plt.title("FLAML — Best Estimator Distribution", weight="bold")
            plt.tight_layout()
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
            plt.close()
            return p.exists()

        outputs.append(
            (
                out_dir / "flaml_best_estimator_dagilimi.png",
                "Best estimator dagilimi",
                "results/flaml/flaml_best_configs.csv",
                _est_dist,
            )
        )
    else:
        total -= 1

    pr_row = paired.loc[paired["Metric"] == "PR_AUC"].iloc[0]
    mcc_row = paired.loc[paired["Metric"] == "MCC"].iloc[0]
    verdict_lines = [
        f"PR-AUC: LogReg {_fmt(pr_row['LogReg_Mean'])} vs FLAML {_fmt(pr_row['FLAML_Mean'])} (delta {_fmt(pr_row['Mean_Delta'])})",
        f"MCC: LogReg {_fmt(mcc_row['LogReg_Mean'])} vs FLAML {_fmt(mcc_row['FLAML_Mean'])} (delta {_fmt(mcc_row['Mean_Delta'])})",
        f"PR-AUC paired wins: LogReg {int(pr_row['LogReg_Wins'])}, FLAML {int(pr_row['FLAML_Wins'])}, tie {int(pr_row['Ties'])}",
        "FLAML did NOT improve outer PR-AUC vs untuned LogReg-L2",
        "VERDICT = PERFORMANCE DECREASE",
        "FLAML NOT retained as primary model",
    ]
    outputs.append(
        (
            out_dir / "flaml_verdict_ozeti.png",
            "FLAML verdict ozeti",
            "results/flaml/flaml_paired_comparison.csv",
            lambda p: save_verdict_summary(
                p,
                "FLAML AutoML Challenger — Verdict",
                verdict_lines,
            ),
        )
    )

    for path, desc, kaynak, fn in outputs:
        success = fn(path)
        if success:
            ok += 1
        manifest.add(str(path.relative_to(CIKTILAR)), desc, kaynak, success)

    manifest.set_section(section, ok, total)
    return ok


def export_final_ozet(manifest: ExportManifest) -> int:
    section = "final_ozet"
    ok = 0
    total = 4
    out_dir = CIKTILAR / "final_ozet"

    bench_path = RESULTS / "biopsy_dx_included_results.csv"
    bench = prepare_results_csv(pd.read_csv(bench_path)) if bench_path.exists() else pd.DataFrame()

    logreg_row = bench.loc[bench["Model"] == "LogReg-L2"].iloc[0] if not bench.empty else None
    et_row = bench.loc[bench["Model"] == "ExtraTrees"].iloc[0] if not bench.empty else None

    decision_lines = [
        "PRIMARY MODEL: Untuned LogReg-L2 (C=0.01, class_weight=balanced)",
        "CHALLENGER: ExtraTrees (higher MCC/specificity, lower recall)",
        "Optuna tuned LogReg-L2: NOT retained (PERFORMANCE DECREASE)",
        "FLAML AutoML challenger: NOT retained (PERFORMANCE DECREASE)",
        "",
        "Rationale:",
        "- LogReg-L2 offers best recall among finalists",
        "- Paired comparison: no clear PR-AUC/MCC superiority vs ExtraTrees",
        "- Interpretability (SHAP + coefficients) supports LogReg-L2",
        "- HPO and AutoML did not improve outer PR-AUC",
    ]
    if logreg_row is not None:
        decision_lines.extend(
            [
                "",
                f"LogReg-L2: PR-AUC={_fmt(logreg_row['PR_AUC_Mean'])}, "
                f"MCC={_fmt(logreg_row['MCC_Mean'])}, "
                f"Recall={_fmt(logreg_row['Recall_Mean'])}",
            ]
        )
    if et_row is not None:
        decision_lines.append(
            f"ExtraTrees: PR-AUC={_fmt(et_row['PR_AUC_Mean'])}, "
            f"MCC={_fmt(et_row['MCC_Mean'])}, "
            f"Recall={_fmt(et_row['Recall_Mean'])}"
        )

    outputs = [
        (
            out_dir / "final_model_karari_ozeti.png",
            "Final model karari ozeti",
            "results/biopsy_dx_included_results.csv + optimization + flaml",
            lambda p: save_verdict_summary(p, "Final Model Decision Summary", decision_lines),
        ),
        (
            out_dir / "model_secim_sureci_akisi.png",
            "Model secim sureci akis diyagrami",
            "pipeline stages (synthetic diagram)",
            lambda p: save_flow_diagram(p),
        ),
    ]

    # Combined results table
    rows = []
    if logreg_row is not None:
        rows.append(
            {
                "Stage": "Benchmark (LogReg-L2)",
                "PR-AUC": _fmt(logreg_row["PR_AUC_Mean"]),
                "MCC": _fmt(logreg_row["MCC_Mean"]),
                "Recall": _fmt(logreg_row["Recall_Mean"]),
                "Note": "Primary model selected",
            }
        )
    if et_row is not None:
        rows.append(
            {
                "Stage": "Benchmark (ExtraTrees)",
                "PR-AUC": _fmt(et_row["PR_AUC_Mean"]),
                "MCC": _fmt(et_row["MCC_Mean"]),
                "Recall": _fmt(et_row["Recall_Mean"]),
                "Note": "Challenger — higher MCC",
            }
        )

    opt_path = RESULTS / "optimization" / "logreg_l2_optuna_comparison.csv"
    if opt_path.exists():
        opt = pd.read_csv(opt_path)
        pr = opt.loc[opt["Metric"] == "PR_AUC"].iloc[0]
        rows.append(
            {
                "Stage": "Optuna LogReg-L2",
                "PR-AUC": _fmt(pr["Tuned_Mean"]),
                "MCC": _fmt(opt.loc[opt["Metric"] == "MCC", "Tuned_Mean"].iloc[0]),
                "Recall": _fmt(opt.loc[opt["Metric"] == "Recall", "Tuned_Mean"].iloc[0]),
                "Note": "NOT retained — PERFORMANCE DECREASE",
            }
        )

    flaml_path = RESULTS / "flaml" / "flaml_vs_logreg_comparison.csv"
    if flaml_path.exists():
        fl = pd.read_csv(flaml_path)
        flaml_row = fl.loc[fl["Model"] == "FLAML Challenger"].iloc[0]
        rows.append(
            {
                "Stage": "FLAML Challenger",
                "PR-AUC": _fmt(flaml_row["PR_AUC"]),
                "MCC": _fmt(flaml_row["MCC"]),
                "Recall": _fmt(flaml_row["Recall"]),
                "Note": "NOT retained — PERFORMANCE DECREASE",
            }
        )

    rows.append(
        {
            "Stage": "SHAP Explainability",
            "PR-AUC": "—",
            "MCC": "—",
            "Recall": "—",
            "Note": "Top: hormonal_answered, Hormonal_Contraceptives_years",
        }
    )

    combined_df = pd.DataFrame(rows)
    outputs.append(
        (
            out_dir / "tum_ana_sonuclar_tek_bakis_tablosu.png",
            "Tum ana sonuclar tek bakis tablosu",
            "multiple results/ sources",
            lambda p, d=combined_df: save_table_png(
                d,
                p,
                "All Key Results — Single View",
                figsize=(14, 4),
            ),
        )
    )

    checkpoint_lines = [
        "Pipeline checkpoint — current status",
        "",
        "[DONE] Benchmark (13 models, Dx Included + ablation)",
        "[DONE] Finalist threshold tuning",
        "[DONE] Paired LogReg-L2 vs ExtraTrees comparison",
        "[DONE] LogReg-L2 SHAP explainability",
        "[DONE] Nested Optuna LogReg-L2 HPO",
        "[DONE] FLAML AutoML challenger",
        "[DONE] Output packaging (ciktilar/)",
        "",
        "Primary model: Untuned LogReg-L2",
        "Next steps: deployment / clinical review (out of scope)",
    ]
    outputs.append(
        (
            out_dir / "current_checkpoint_ozeti.png",
            "Current checkpoint ozeti",
            "project status summary",
            lambda p: save_verdict_summary(
                p,
                "Current Project Checkpoint",
                checkpoint_lines,
            ),
        )
    )

    for path, desc, kaynak, fn in outputs:
        success = fn(path)
        if success:
            ok += 1
        manifest.add(str(path.relative_to(CIKTILAR)), desc, kaynak, success)

    manifest.set_section(section, ok, total)
    return ok


def write_manifest_files(manifest: ExportManifest) -> None:
    rows = [
        {
            "dosya": e.dosya,
            "aciklama": e.aciklama,
            "kaynak": e.kaynak,
            "basarili": e.basarili,
        }
        for e in manifest.entries
    ]
    df = pd.DataFrame(rows)
    df.to_csv(CIKTILAR / "uretilen_ciktilar_listesi.csv", index=False)

    lines = [
        "# Ciktilar Indeksi",
        "",
        "Sunum ve rapor icin uretilen PNG ciktilar.",
        "",
        "## Klasor Yapisi",
        "",
        "- `benchmark/` — model karsilastirma ve paired comparison",
        "- `shap/` — LogReg explainability gorselleri",
        "- `optuna_logreg/` — Optuna HPO sonuclari",
        "- `flaml/` — FLAML challenger sonuclari",
        "- `final_ozet/` — final karar ve ozet",
        "",
        "## Dosya Listesi",
        "",
        "| Dosya | Aciklama | Kaynak |",
        "| --- | --- | --- |",
    ]
    for e in manifest.entries:
        status = "OK" if e.basarili else "BASARISIZ"
        lines.append(f"| `{e.dosya}` | {e.aciklama} ({status}) | `{e.kaynak}` |")

    (CIKTILAR / "index.md").write_text("\n".join(lines), encoding="utf-8")


def print_export_summary(manifest: ExportManifest) -> None:
    total_ok = sum(1 for e in manifest.entries if e.basarili)
    total_all = len(manifest.entries)

    print("\n=== CIKTI PAKETLEME TAMAMLANDI ===")
    for section, (ok, expected) in manifest.section_counts.items():
        print(f"  {section + '/':<18} {ok}/{expected}")
    print(f"\n  TOPLAM: {total_ok}/{total_all} dosya basariyla uretildi")
    print(f"\n  Manifest: {CIKTILAR / 'index.md'}")
    print(f"            {CIKTILAR / 'uretilen_ciktilar_listesi.csv'}")
    print(f"  Cikti klasoru: {CIKTILAR}")

    failed = [e.dosya for e in manifest.entries if not e.basarili]
    if failed:
        print("\n  Basarisiz:")
        for f in failed:
            print(f"    - {f}")


def run_export_ciktilar() -> ExportManifest:
    """Tum ciktilari uret ve manifest kaydet."""
    _ensure_dirs()
    manifest = ExportManifest()

    export_benchmark(manifest)
    export_shap(manifest)
    export_optuna(manifest)
    export_flaml(manifest)
    export_final_ozet(manifest)

    write_manifest_files(manifest)
    print_export_summary(manifest)
    return manifest
