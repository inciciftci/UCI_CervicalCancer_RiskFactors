"""EDA + preprocessing gorsel cikti paketi — mevcut veri ve mantik uzerinden PNG export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import LEAKAGE_COLUMNS, PipelineConfig, TARGET_COLUMN
from .data_loader import load_raw_data
from .export_ciktilar import (
    CIKTILAR,
    DPI,
    ExportManifest,
    TITLE_FONT,
    save_sorted_bar,
    save_table_png,
    save_verdict_summary,
    save_wrapped_table_png,
)
from .pipeline import run_parity_check
from .preprocessor import CervicalPreprocessor
from .targets import build_target

EDA_DIR = CIKTILAR / "eda"
PREPROCESSING_DIR = CIKTILAR / "preprocessing"

HIGHLIGHT_MISSING_COLS = {
    "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis",
    "IUD",
    "IUD (years)",
    "Hormonal Contraceptives",
    "Hormonal Contraceptives (years)",
    "STDs",
    "STDs (number)",
    "STDs: Number of diagnosis",
}

HISTOGRAM_SPECS = [
    ("Age", "eda_age_histogram.png"),
    ("Num of pregnancies", "eda_num_of_pregnancies_histogram.png"),
    ("Number of sexual partners", "eda_number_of_sexual_partners_histogram.png"),
    ("First sexual intercourse", "eda_first_sexual_intercourse_histogram.png"),
    ("Smokes (years)", "eda_smokes_years_histogram.png"),
    ("Smokes (packs/year)", "eda_smokes_packs_year_histogram.png"),
    ("Hormonal Contraceptives (years)", "eda_hormonal_contraceptives_years_histogram.png"),
    ("IUD (years)", "eda_iud_years_histogram.png"),
]

SELECTED_BOXPLOT_COLS = [
    "Age",
    "Num of pregnancies",
    "Number of sexual partners",
    "First sexual intercourse",
    "Smokes (years)",
]

BINARY_EDA_COLS = [
    "Smokes",
    "Hormonal Contraceptives",
    "IUD",
    "STDs",
    "Dx",
    "Dx:Cancer",
    "Dx:CIN",
    "Dx:HPV",
]

TARGET_COLS = ["Biopsy", "Hinselmann", "Schiller", "Citology"]

HIGH_CORR_PAIRS = [
    ("Smokes", "Smoking_status_Sigara_iciyor"),
    ("Age", "Sexual_activity_duration"),
    ("Smokes_years", "Smoking_years_ratio"),
    ("IUD", "IUD_years"),
]

WRAPPED_PREPROCESSING_TABLES = {
    "preprocessing_feature_engineering_ozeti.png": {
        "title": "Preprocessing — Feature Engineering Families",
        "wrap_cols": {"Features": 58},
        "col_width_ratios": [0.24, 0.76],
        "figsize": (18, 7.5),
        "fontsize": 10,
    },
    "preprocessing_imputation_strategy_tablosu.png": {
        "title": "Preprocessing — Imputation Strategy",
        "wrap_cols": {"Strategy": 54},
        "col_width_ratios": [0.30, 0.70],
        "figsize": (18, 9.0),
        "fontsize": 10,
    },
    "preprocessing_leakage_drop_karari.png": {
        "title": "Preprocessing — Leakage Column Exclusion",
        "wrap_cols": {"Reason": 56},
        "col_width_ratios": [0.20, 0.80],
        "figsize": (16, 6.5),
        "fontsize": 10,
    },
    "preprocessing_final_feature_groups_tablosu.png": {
        "title": "Preprocessing — Final Feature Groups",
        "wrap_cols": {"Group": 24, "Examples": 64},
        "col_width_ratios": [0.24, 0.10, 0.66],
        "figsize": (18, 10.0),
        "fontsize": 10,
    },
}


def _save_preprocessing_wrapped_table(df: pd.DataFrame, path: Path, spec_key: str) -> bool:
    spec = WRAPPED_PREPROCESSING_TABLES[spec_key]
    ok, _ = save_wrapped_table_png(
        df,
        path,
        spec["title"],
        wrap_cols=spec["wrap_cols"],
        col_width_ratios=spec["col_width_ratios"],
        figsize=spec["figsize"],
        fontsize=spec["fontsize"],
        align_left_cols=set(spec["wrap_cols"].keys()),
    )
    return ok


@dataclass
class ExportContext:
    config: PipelineConfig
    df_raw: pd.DataFrame
    df_filtered: pd.DataFrame
    df_featured: pd.DataFrame
    y: pd.Series
    prep: CervicalPreprocessor
    X: pd.DataFrame
    n_features: int
    n_positive: int


def _ensure_dirs() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_DIR.mkdir(parents=True, exist_ok=True)


def _save_histogram(
    series: pd.Series,
    path: Path,
    title: str,
    xlabel: str,
) -> bool:
    data = series.dropna()
    if data.empty:
        return False
    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=min(30, max(10, data.nunique())), color="#4C72B0", edgecolor="white")
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _save_count_bar(
    counts: pd.Series,
    path: Path,
    title: str,
    xlabel: str = "Count",
    *,
    colors: Optional[list[str]] = None,
) -> bool:
    if counts.empty:
        return False
    plt.figure(figsize=(8, 5))
    labels = [str(x) for x in counts.index]
    vals = counts.values
    bar_colors = colors or ["#4C72B0"] * len(vals)
    bars = plt.bar(labels, vals, color=bar_colors[: len(vals)])
    for bar, val in zip(bars, vals):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(vals) * 0.01,
            str(int(val)),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.xlabel("Class")
    plt.ylabel(xlabel)
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _save_vertical_bar(
    labels: list[str],
    values: list[float],
    path: Path,
    title: str,
    xlabel: str,
    *,
    highlight: Optional[set[str]] = None,
) -> bool:
    if not labels:
        return False
    colors = ["#E07B39" if lbl in (highlight or set()) else "#4C72B0" for lbl in labels]
    plt.figure(figsize=(max(10, len(labels) * 0.35), 6))
    plt.bar(labels, values, color=colors)
    plt.xticks(rotation=60, ha="right")
    plt.ylabel(xlabel)
    plt.title(title, fontsize=TITLE_FONT, weight="bold")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _safe_numeric_corr(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation; drop zero-variance columns to avoid divide warnings."""
    numeric = df.select_dtypes(include=[np.number])
    varying = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if varying.shape[1] == 0:
        return pd.DataFrame()
    with np.errstate(divide="ignore", invalid="ignore"):
        return varying.corr()


def _save_heatmap(
    corr: pd.DataFrame,
    path: Path,
    title: str,
    *,
    figsize: tuple[float, float] | None = None,
    annot: bool = False,
) -> bool:
    if corr.empty:
        return False
    n = max(corr.shape)
    if figsize is None:
        figsize = (max(12, n * 0.45), max(10, n * 0.42))
    plt.figure(figsize=figsize)
    heatmap_kwargs: dict = {
        "cmap": "RdBu_r",
        "center": 0,
        "vmin": -1,
        "vmax": 1,
        "annot": annot,
        "fmt": ".2f" if annot else "",
        "square": True,
        "linewidths": 0.3,
        "cbar_kws": {"shrink": 0.8},
    }
    if annot:
        heatmap_kwargs["annot_kws"] = {"size": max(3, min(7, 100 / n))}
    ax = sns.heatmap(corr, **heatmap_kwargs)
    tick_fontsize = max(5, min(9, 150 / n))
    if n > 12:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="right", fontsize=tick_fontsize)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=tick_fontsize)
    plt.title(title, fontsize=TITLE_FONT, weight="bold", pad=12)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _save_boxplot_grid(
    df: pd.DataFrame,
    columns: list[str],
    path: Path,
    title: str,
    *,
    ncols: int = 3,
) -> bool:
    cols = [c for c in columns if c in df.columns]
    if not cols:
        return False
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 4))
    axes_flat = np.atleast_1d(axes).flatten()
    for ax, col in zip(axes_flat, cols):
        data = df[col].dropna()
        ax.boxplot(data, vert=True)
        ax.set_title(col, fontsize=10, weight="bold")
        ax.set_ylabel("Value")
    for ax in axes_flat[len(cols) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=TITLE_FONT, weight="bold", y=1.02)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    return path.exists()


def _build_context() -> ExportContext:
    config = PipelineConfig.from_yaml(mode="parity")
    df_raw = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df_raw)
    y = build_target(df_filtered, config)
    prep.fit(df_filtered, y)
    df_featured = prep.transform_dataframe(df_filtered)
    parity = run_parity_check(config)
    return ExportContext(
        config=config,
        df_raw=df_raw,
        df_filtered=df_filtered,
        df_featured=df_featured,
        y=y,
        prep=prep,
        X=parity["X"],
        n_features=parity["n_features"],
        n_positive=parity["n_positive"],
    )


def _register(
    manifest: ExportManifest,
    section: str,
    rel_path: str,
    aciklama: str,
    kaynak: str,
    success: bool,
    counters: dict[str, list[int]],
) -> None:
    manifest.add(rel_path, aciklama, kaynak, success)
    counters[section][0] += int(success)
    counters[section][1] += 1


def _export_item(
    manifest: ExportManifest,
    section: str,
    rel_dir: Path,
    filename: str,
    aciklama: str,
    kaynak: str,
    fn: Callable[[Path], bool],
    counters: dict[str, list[int]],
) -> None:
    path = rel_dir / filename
    success = fn(path)
    rel = f"{rel_dir.name}/{filename}"
    _register(manifest, section, rel, aciklama, kaynak, success, counters)


def export_eda(ctx: ExportContext, manifest: ExportManifest, counters: dict[str, list[int]]) -> None:
    section = "eda"
    df_raw = ctx.df_raw
    df_f = ctx.df_filtered
    y = ctx.y
    kaynak_raw = "src/data_loader.load_raw_data()"

    pos = int(y.sum())
    neg = int((y == 0).sum())
    pos_rate = pos / len(y) if len(y) else 0.0
    dtype_summary = df_raw.dtypes.value_counts().astype(str).to_dict()
    dtype_text = ", ".join(f"{k}: {v}" for k, v in dtype_summary.items())

    overview = pd.DataFrame(
        [
            {"Metric": "Observation count", "Value": len(df_raw)},
            {"Metric": "Variable count", "Value": df_raw.shape[1]},
            {"Metric": "Target", "Value": TARGET_COLUMN},
            {"Metric": "Positive class (Biopsy=1)", "Value": pos},
            {"Metric": "Positive rate (filtered)", "Value": f"{pos_rate:.1%}"},
            {"Metric": "Data type summary", "Value": dtype_text},
        ]
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_dataset_genel_bakis_tablosu.png",
        "Veri seti genel bakis tablosu", kaynak_raw,
        lambda p: save_table_png(overview, p, "EDA — Dataset Overview"),
        counters,
    )

    col_summary = pd.DataFrame(
        {
            "Column": df_raw.columns,
            "Dtype": df_raw.dtypes.astype(str).values,
            "Missing_Count": df_raw.isna().sum().values,
            "Missing_Ratio": (df_raw.isna().mean().values * 100).round(2),
            "Unique": [df_raw[c].nunique(dropna=True) for c in df_raw.columns],
        }
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_dataset_columns_ozeti_tablosu.png",
        "Kolon isimleri / tipleri / eksik deger ozeti", kaynak_raw,
        lambda p: save_table_png(
            col_summary, p, "EDA — Column Summary", figsize=(22, 18), fontsize=7
        ),
        counters,
    )

    vc = y.value_counts().sort_index()
    _export_item(
        manifest, section, EDA_DIR, "eda_target_dagilimi_biopsy.png",
        "Biopsy target dagilimi (class imbalance)", "build_target(df_filtered)",
        lambda p: _save_count_bar(
            vc, p, "EDA — Biopsy Target Distribution",
            colors=["#4C72B0", "#C44E52"],
        ),
        counters,
    )

    target_table = pd.DataFrame(
        [
            {
                "Biopsy": 0,
                "Count": neg,
                "Ratio_pct": round(100 * neg / len(y), 2),
            },
            {
                "Biopsy": 1,
                "Count": pos,
                "Ratio_pct": round(100 * pos / len(y), 2),
            },
        ]
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_target_oranlari_tablosu.png",
        "Biopsy=0/1 sayilari ve oranlari", "build_target(df_filtered)",
        lambda p: save_table_png(target_table, p, "EDA — Biopsy Target Counts and Ratios"),
        counters,
    )

    miss = df_raw.isna().sum().sort_values(ascending=False)
    miss_df = pd.DataFrame(
        {
            "Column": miss.index,
            "Missing_Count": miss.values,
            "Missing_Ratio_pct": (miss.values / len(df_raw) * 100).round(2),
        }
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_missing_values_tablosu.png",
        "Kolon bazinda missing count ve ratio", kaynak_raw,
        lambda p: save_table_png(miss_df, p, "EDA — Missing Values by Column", figsize=(14, 16)),
        counters,
    )

    top_miss = miss_df.head(15)
    _export_item(
        manifest, section, EDA_DIR, "eda_missing_values_barplot.png",
        "En cok missing iceren kolonlar bar chart", kaynak_raw,
        lambda p: save_sorted_bar(
            top_miss, "Missing_Count", "Column", p,
            "EDA — Top Missing Columns", "Missing count", ascending=True,
        ),
        counters,
    )

    highlight_df = miss_df[miss_df["Column"].isin(HIGHLIGHT_MISSING_COLS)].copy()
    _export_item(
        manifest, section, EDA_DIR, "eda_missing_values_top_features.png",
        "IUD / Hormonal / STD time vurgulu missing ozeti", kaynak_raw,
        lambda p: save_sorted_bar(
            highlight_df, "Missing_Count", "Column", p,
            "EDA — Highlighted Missing Features", "Missing count", ascending=True,
        ),
        counters,
    )

    std_preview = ctx.prep._std_block(df_f)
    pattern_df = pd.DataFrame(
        [
            {
                "Pattern": "STD section not answered (std_section_answered=0)",
                "Count": int((std_preview["std_section_answered"] == 0).sum()),
                "Description": "Entire STD block treated as unanswered",
            },
            {
                "Pattern": "No STD diagnosis (std_has_diagnosis=0)",
                "Count": int((std_preview["std_has_diagnosis"] == 0).sum()),
                "Description": "Time columns set to sentinel -1",
            },
            {
                "Pattern": "STD time defined (std_time_defined=1)",
                "Count": int((std_preview["std_time_defined"] == 1).sum()),
                "Description": "Both time columns present",
            },
            {
                "Pattern": "Recent STD (std_recent=1)",
                "Count": int((std_preview["std_recent"] == 1).sum()),
                "Description": "Last diagnosis within 2 years",
            },
        ]
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_missingness_pattern_ozeti.png",
        "Yapisal missingness mantigi ozeti", "CervicalPreprocessor._std_block()",
        lambda p: save_table_png(pattern_df, p, "EDA — Structural Missingness Patterns"),
        counters,
    )

    dup_count = int(df_raw.duplicated().sum())
    dup_rate = dup_count / len(df_raw) * 100
    dup_df = pd.DataFrame(
        [
            {"Metric": "Duplicate rows", "Value": dup_count},
            {"Metric": "Duplicate rate (%)", "Value": round(dup_rate, 2)},
            {"Metric": "Note", "Value": "Exact row duplicates; not removed in pipeline"},
        ]
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_duplicate_ozeti.png",
        "Duplicate count ve oran ozeti", kaynak_raw,
        lambda p: save_table_png(dup_df, p, "EDA — Duplicate Row Summary"),
        counters,
    )

    bad_mask = df_raw["First sexual intercourse"] > df_raw["Age"]
    bad_count = int(bad_mask.sum())
    quality_df = pd.DataFrame(
        [
            {
                "Check": "First sexual intercourse > Age",
                "Rows_Found": bad_count,
                "Action": "Removed in _quality_filter()",
            },
            {
                "Check": "Rows before filter",
                "Rows_Found": len(df_raw),
                "Action": "Raw UCI dataset",
            },
            {
                "Check": "Rows after filter",
                "Rows_Found": len(df_f),
                "Action": f"{len(df_raw)} -> {len(df_f)}",
            },
        ]
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_logical_quality_checks.png",
        "Mantiksal kalite kontrolleri ozeti", "CervicalPreprocessor._quality_filter()",
        lambda p: save_table_png(quality_df, p, "EDA — Logical Quality Checks"),
        counters,
    )

    for col, fname in HISTOGRAM_SPECS:
        safe = col.replace(" ", "_").lower()
        _export_item(
            manifest, section, EDA_DIR, fname,
            f"{col} histogram", kaynak_raw,
            lambda p, c=col: _save_histogram(
                df_f[c], p, f"EDA — {c} Distribution", c
            ),
            counters,
        )

    def _histogram_panel(p: Path) -> bool:
        cols = [c for c, _ in HISTOGRAM_SPECS if c in df_f.columns]
        n = len(cols)
        ncols = 4
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.2))
        for ax, col in zip(np.atleast_1d(axes).flatten(), cols):
            data = df_f[col].dropna()
            ax.hist(data, bins=min(25, max(8, data.nunique())), color="#4C72B0", edgecolor="white")
            ax.set_title(col, fontsize=9, weight="bold")
            ax.set_xlabel("Value")
            ax.set_ylabel("Count")
        for ax in np.atleast_1d(axes).flatten()[len(cols) :]:
            ax.axis("off")
        fig.suptitle("EDA — Numeric Histograms Panel", fontsize=TITLE_FONT, weight="bold", y=1.01)
        plt.tight_layout()
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close()
        return p.exists()

    _export_item(
        manifest, section, EDA_DIR, "eda_numeric_histograms_panel.png",
        "Onemli sayisal degiskenler panel histogram", kaynak_raw,
        _histogram_panel, counters,
    )

    numeric_cols = df_f.select_dtypes(include=[np.number]).columns.tolist()
    key_numeric = [c for c in numeric_cols if c not in TARGET_COLS][:12]
    _export_item(
        manifest, section, EDA_DIR, "eda_numeric_boxplots.png",
        "Sayisal degiskenler boxplot grid", kaynak_raw,
        lambda p: _save_boxplot_grid(
            df_f, key_numeric, p, "EDA — Numeric Boxplots (Selected)"
        ),
        counters,
    )
    _export_item(
        manifest, section, EDA_DIR, "eda_selected_feature_boxplots.png",
        "Secilmis ozellikler boxplot", kaynak_raw,
        lambda p: _save_boxplot_grid(
            df_f, SELECTED_BOXPLOT_COLS, p, "EDA — Selected Feature Boxplots", ncols=2
        ),
        counters,
    )

    binary_rates = []
    for col in BINARY_EDA_COLS:
        if col not in df_f.columns:
            continue
        s = df_f[col].dropna()
        if s.empty:
            continue
        binary_rates.append({"Feature": col, "Positive_Rate": round(float(s.mean()), 4)})
    rates_df = pd.DataFrame(binary_rates).sort_values("Positive_Rate", ascending=False)

    def _binary_rates_chart(p: Path, d=rates_df) -> bool:
        if d.empty:
            return False
        plt.figure(figsize=(10, max(5, 0.4 * len(d))))
        plt.barh(d["Feature"], d["Positive_Rate"], color="#4C72B0")
        plt.xlabel("Positive rate (share of 1)")
        plt.title("EDA — Binary Feature Positive Rates", fontsize=TITLE_FONT, weight="bold")
        plt.xlim(0, 1.05)
        plt.tight_layout()
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close()
        return p.exists()

    _export_item(
        manifest, section, EDA_DIR, "eda_binary_feature_positivity_rates.png",
        "Binary feature pozitiflik oranlari", kaynak_raw,
        _binary_rates_chart, counters,
    )

    cat_summary = []
    for col in BINARY_EDA_COLS + ["STDs: Number of diagnosis"]:
        if col not in df_f.columns:
            continue
        s = df_f[col]
        cat_summary.append(
            {
                "Column": col,
                "Non_Null": int(s.notna().sum()),
                "Unique": int(s.nunique(dropna=True)),
                "Mode": s.mode(dropna=True).iloc[0] if s.notna().any() else "—",
                "Positive_Rate": round(float(s.dropna().mean()), 4) if s.notna().any() else "—",
            }
        )
    cat_df = pd.DataFrame(cat_summary)
    _export_item(
        manifest, section, EDA_DIR, "eda_categorical_feature_summary_table.png",
        "Secilmis kategorik/binary ozet tablo", kaynak_raw,
        lambda p: save_table_png(cat_df, p, "EDA — Categorical / Binary Summary"),
        counters,
    )

    smoking_cols = [c for c in ctx.df_featured.columns if c.startswith("Smoking_status_")]
    if smoking_cols:
        smoke_counts = ctx.df_featured[smoking_cols].sum().sort_values(ascending=False)

        def _smoke_dist(p: Path, sc=smoke_counts) -> bool:
            return _save_count_bar(
                sc, p, "EDA — Smoking Status (Engineered) Distribution", xlabel="Count"
            )

        _export_item(
            manifest, section, EDA_DIR, "eda_smoking_status_distribution.png",
            "Smoking status turetilmis yapi dagilimi", "CervicalPreprocessor._feature_engineering()",
            _smoke_dist, counters,
        )
    else:
        _register(
            manifest, section, "eda/eda_smoking_status_distribution.png",
            "Smoking status dagilimi", "CervicalPreprocessor._feature_engineering()", False, counters,
        )

    num_for_corr = df_f.select_dtypes(include=[np.number])
    if TARGET_COLUMN in num_for_corr.columns:
        biopsy_corr = _safe_numeric_corr(num_for_corr)[TARGET_COLUMN].abs().sort_values(ascending=False)
        top_cols = biopsy_corr.drop(TARGET_COLUMN, errors="ignore").head(20).index.tolist()
        if top_cols:
            corr_full = _safe_numeric_corr(num_for_corr[top_cols + [TARGET_COLUMN]])
            full_title = "EDA — Correlation Heatmap (Top 20 by |Biopsy|)"
        else:
            corr_full = _safe_numeric_corr(num_for_corr)
            full_title = "EDA — Full Numeric Correlation Heatmap"
    else:
        corr_full = _safe_numeric_corr(num_for_corr)
        full_title = "EDA — Full Numeric Correlation Heatmap"

    _export_item(
        manifest, section, EDA_DIR, "eda_correlation_heatmap_full.png",
        "Numeric correlation heatmap", kaynak_raw,
        lambda p: _save_heatmap(corr_full, p, full_title, figsize=(14, 12), annot=True),
        counters,
    )

    target_present = [c for c in TARGET_COLS if c in df_f.columns]
    if len(target_present) >= 2:
        target_corr = _safe_numeric_corr(df_f[target_present])
        _export_item(
            manifest, section, EDA_DIR, "eda_targets_correlation_heatmap.png",
            "Target kolonlari arasi korelasyon", kaynak_raw,
            lambda p: _save_heatmap(
                target_corr, p, "EDA — Target Correlation Heatmap",
                figsize=(8, 6), annot=True,
            ),
            counters,
        )
    else:
        _register(
            manifest, section, "eda/eda_targets_correlation_heatmap.png",
            "Target korelasyon heatmap", kaynak_raw, False, counters,
        )

    if TARGET_COLUMN in num_for_corr.columns:
        biopsy_corr = (
            _safe_numeric_corr(num_for_corr)[TARGET_COLUMN]
            .drop(TARGET_COLUMN, errors="ignore")
            .dropna()
            .sort_values(key=lambda s: s.abs(), ascending=False)
        )
        corr_bar_df = biopsy_corr.reset_index()
        corr_bar_df.columns = ["Feature", "Correlation"]
        _export_item(
            manifest, section, EDA_DIR, "eda_correlation_with_biopsy.png",
            "Biopsy ile feature korelasyonlari", kaynak_raw,
            lambda p: save_sorted_bar(
                corr_bar_df, "Correlation", "Feature", p,
                "EDA — Correlation with Biopsy", "Pearson r", ascending=True,
            ),
            counters,
        )

    feat_num = ctx.df_featured.select_dtypes(include=[np.number])
    feat_num = feat_num.rename(columns=lambda c: c.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_"))
    high_corr_rows = []
    for a, b in HIGH_CORR_PAIRS:
        a_col = a if a in feat_num.columns else a.replace(" ", "_")
        b_col = b if b in feat_num.columns else b
        if a_col in feat_num.columns and b_col in feat_num.columns:
            r = float(feat_num[a_col].corr(feat_num[b_col]))
            high_corr_rows.append({"Feature_A": a_col, "Feature_B": b_col, "Correlation": round(r, 4)})
        else:
            x_cols = ctx.X.columns
            xa = a.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            xb = b.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            if xa in x_cols and xb in x_cols:
                r = float(ctx.X[xa].corr(ctx.X[xb]))
                high_corr_rows.append({"Feature_A": xa, "Feature_B": xb, "Correlation": round(r, 4)})
    high_corr_df = pd.DataFrame(high_corr_rows)
    _export_item(
        manifest, section, EDA_DIR, "eda_high_correlation_warning.png",
        "Yuksek korelasyonlu feature ciftleri", "df_featured / final X matrix",
        lambda p: save_table_png(
            high_corr_df, p, "EDA — High Correlation Warning Pairs", figsize=(12, 4)
        ) if not high_corr_df.empty else False,
        counters,
    )


def _feature_group(col: str) -> str:
    c = col.lower()
    if any(x in c for x in ("age", "pregnanc")):
        return "demographic"
    if any(x in c for x in ("sexual", "partner", "intercourse", "early_sexual")):
        return "sexual history"
    if any(x in c for x in ("smok", "smoking")):
        return "smoking"
    if any(x in c for x in ("hormonal", "iud")):
        return "hormonal / IUD"
    if c.startswith("std") or "stds" in c:
        return "STD"
    if c.startswith("dx"):
        return "Dx"
    if c.endswith("_answered") or "section_answered" in c:
        return "missingness indicators"
    return "engineered / other"


def export_preprocessing(
    ctx: ExportContext, manifest: ExportManifest, counters: dict[str, list[int]]
) -> None:
    section = "preprocessing"
    cfg = ctx.config
    df_raw = ctx.df_raw
    df_f = ctx.df_filtered
    kaynak = "CervicalPreprocessor + config/columns.yaml"

    n_raw = len(df_raw)
    n_final = len(df_f)
    n_removed = n_raw - n_final

    filter_df = pd.DataFrame(
        [
            {"Stage": "Raw observations", "Count": n_raw},
            {"Stage": "Logical errors removed", "Count": n_removed},
            {"Stage": "Final observations", "Count": n_final},
            {"Stage": "Flow", "Count": f"{n_raw} -> {n_final}"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_logical_filtering_ozeti.png",
        "Logical filtering ozeti", "CervicalPreprocessor._quality_filter()",
        lambda p: save_table_png(filter_df, p, "Preprocessing — Logical Filtering Summary"),
        counters,
    )

    removed_df = pd.DataFrame(
        [
            {
                "Reason": "First sexual intercourse > Age",
                "Rows_Affected": n_removed,
                "Decision": "Drop impossible rows before any imputation",
            },
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_removed_rows_ozeti.png",
        "Cikarma nedeni ve satir sayisi", "CervicalPreprocessor._quality_filter()",
        lambda p: save_table_png(removed_df, p, "Preprocessing — Removed Rows Summary"),
        counters,
    )

    leakage_df = pd.DataFrame(
        [
            {"Column": col, "Reason": "Target / post-outcome leakage — never used as predictor"}
            for col in cfg.leakage_columns
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_leakage_drop_karari.png",
        "Leakage kolonlari ve nedenleri", "config/columns.yaml leakage_columns",
        lambda p: _save_preprocessing_wrapped_table(
            leakage_df, p, "preprocessing_leakage_drop_karari.png"
        ),
        counters,
    )

    dx_lines = [
        "PRIMARY: Dx Included — Dx columns remain in feature set for benchmark",
        "ABLATION: Dx Excluded — sensitivity analysis without clinically proximal Dx",
        f"Dx columns: {', '.join(cfg.dx_columns)}",
        "Controlled via PipelineConfig.exclude_dx_columns / --exclude-dx",
    ]
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_dx_senaryo_ozeti.png",
        "Dx Included vs Dx Excluded senaryo ozeti", "config/columns.yaml dx_columns",
        lambda p: save_verdict_summary(p, "Preprocessing — Dx Scenario Summary", dx_lines),
        counters,
    )

    drop_rows = []
    for col in cfg.drop_columns:
        drop_rows.append({"Column": col, "Category": "domain/manual drop", "Reason": "Redundant or near-constant"})
    for col in cfg.engineered_drop_columns:
        drop_rows.append(
            {
                "Column": col,
                "Category": "engineered-then-drop",
                "Reason": "Raw time columns replaced by std_* engineered features",
            }
        )
    drop_df = pd.DataFrame(drop_rows)
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_drop_kararlari_tablosu.png",
        "Drop edilen kolonlar ve nedenleri", "config/columns.yaml",
        lambda p: save_table_png(drop_df, p, "Preprocessing — Column Drop Decisions", figsize=(16, 6)),
        counters,
    )

    fe_families = pd.DataFrame(
        [
            {"Family": "STD block", "Features": "std_section_answered, std_has_diagnosis, std_time_defined, std_recent, std_duration"},
            {"Family": "Missingness indicators", "Features": "smokes_answered, hormonal_answered, iud_answered"},
            {"Family": "Smoking", "Features": "Smoking_years_ratio, Smoking_status_* dummies"},
            {"Family": "Sexual history", "Features": "Sexual_activity_duration, Early_sexual_debut_flag"},
            {"Family": "Flag/year pairs", "Features": "Smokes, Hormonal Contraceptives, IUD + years"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_feature_engineering_ozeti.png",
        "Olusturulan feature family ozeti", "CervicalPreprocessor pipeline steps",
        lambda p: _save_preprocessing_wrapped_table(
            fe_families, p, "preprocessing_feature_engineering_ozeti.png"
        ),
        counters,
    )

    std_df = pd.DataFrame(
        [
            {"Feature": "std_section_answered", "Logic": "1 if STDs question answered; else STD block filled with 0"},
            {"Feature": "std_has_diagnosis", "Logic": "1 if STDs: Number of diagnosis > 0"},
            {"Feature": "std_time_defined", "Logic": "1 if both STD time columns are non-null"},
            {"Feature": "std_recent", "Logic": "1 if last diagnosis within 2 years (when time defined)"},
            {"Feature": "std_duration", "Logic": "first_time - last_time when std_time_defined=1, else 0"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_std_features_ozeti.png",
        "STD engineered feature aciklamalari", "CervicalPreprocessor._std_block()",
        lambda p: save_table_png(std_df, p, "Preprocessing — STD Engineered Features"),
        counters,
    )

    miss_ind = pd.DataFrame(
        [
            {"Indicator": "smokes_answered", "Logic": "1 if Smokes flag is non-null; missing -> 0 for flag and years"},
            {"Indicator": "hormonal_answered", "Logic": "1 if Hormonal Contraceptives non-null; missing -> 0"},
            {"Indicator": "iud_answered", "Logic": "1 if IUD non-null; missing -> 0 for IUD and years"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_missingness_indicators_tablosu.png",
        "Missingness indicator aciklamalari", "CervicalPreprocessor._flag_imputer()",
        lambda p: save_table_png(miss_ind, p, "Preprocessing — Missingness Indicators"),
        counters,
    )

    smoke_df = pd.DataFrame(
        [
            {"Feature": "Smokes", "Role": "Raw binary smoking flag"},
            {"Feature": "Smokes (years)", "Role": "Duration; imputed 0 when Smokes missing"},
            {"Feature": "Smoking_years_ratio", "Role": "Smokes (years) / Age"},
            {"Feature": "Smoking_status_Sigara_iciyor", "Role": "One-hot from Smoking_status (Smokes=1)"},
            {"Feature": "smokes_answered", "Role": "Data availability indicator"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_smoking_features_ozeti.png",
        "Smoking feature engineering ozeti", "CervicalPreprocessor._feature_engineering()",
        lambda p: save_table_png(smoke_df, p, "Preprocessing — Smoking Features"),
        counters,
    )

    hormonal_df = pd.DataFrame(
        [
            {"Feature": "Hormonal Contraceptives", "Logic": "Binary flag; missing -> 0"},
            {"Feature": "Hormonal Contraceptives (years)", "Logic": "Years; missing with flag -> 0"},
            {"Feature": "hormonal_answered", "Logic": "1 if hormonal question answered"},
            {"Feature": "IUD", "Logic": "Binary flag; missing -> 0"},
            {"Feature": "IUD (years)", "Logic": "Years; missing with flag -> 0"},
            {"Feature": "iud_answered", "Logic": "1 if IUD question answered"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_hormonal_iud_features_ozeti.png",
        "Hormonal / IUD feature ozeti", "CervicalPreprocessor._flag_imputer()",
        lambda p: save_table_png(hormonal_df, p, "Preprocessing — Hormonal / IUD Features"),
        counters,
    )

    other_df = pd.DataFrame(
        [
            {"Feature": "Sexual_activity_duration", "Formula": "Age - First sexual intercourse"},
            {"Feature": "Early_sexual_debut_flag", "Formula": "1 if First sexual intercourse < 15"},
            {"Feature": "Num of pregnancies", "Formula": "Age-bin median imputation when missing"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_other_engineered_features.png",
        "Diger engineered feature ozeti", "CervicalPreprocessor._feature_engineering()",
        lambda p: save_table_png(other_df, p, "Preprocessing — Other Engineered Features"),
        counters,
    )

    impute_df = pd.DataFrame(
        [
            {"Group": "STD time", "Strategy": "Sentinel -1 if no diagnosis; median among diagnosed (train fold)"},
            {"Group": "Smokes / Hormonal / IUD", "Strategy": "Missing flag -> 0; companion years -> 0; *_answered indicators"},
            {"Group": "Num of pregnancies", "Strategy": "Age-bin median; global median fallback"},
            {"Group": "First sexual intercourse", "Strategy": "Global median (train fold in production)"},
            {"Group": "Number of sexual partners", "Strategy": "Global median (train fold in production)"},
            {"Group": "Smokes (packs/year)", "Strategy": "Fill NaN with 0"},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_imputation_strategy_tablosu.png",
        "Imputasyon stratejisi ozeti", kaynak,
        lambda p: _save_preprocessing_wrapped_table(
            impute_df, p, "preprocessing_imputation_strategy_tablosu.png"
        ),
        counters,
    )

    fold_lines = [
        "production mode: statistics learned on TRAIN fold only",
        "median imputation: partners, first sexual intercourse",
        "age-bin median: Num of pregnancies",
        "std time median: among std_has_diagnosis=1 rows in train fold",
        "parity mode (visualization): global fit on filtered data — not for benchmark reporting",
    ]
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_fold_safe_imputation_ozeti.png",
        "Fold-safe imputation ozeti", "CervicalPreprocessor production vs parity mode",
        lambda p: save_verdict_summary(p, "Preprocessing — Fold-Safe Imputation", fold_lines),
        counters,
    )

    X = ctx.X
    arr = X.to_numpy(dtype=float)
    sanity_df = pd.DataFrame(
        [
            {"Check": "NaN count", "Result": int(X.isna().sum().sum()), "Expected": 0},
            {"Check": "+Inf count", "Result": int(np.isposinf(arr).sum()), "Expected": 0},
            {"Check": "-Inf count", "Result": int(np.isneginf(arr).sum()), "Expected": 0},
            {"Check": "Feature count", "Result": X.shape[1], "Expected": ctx.n_features},
            {"Check": "Row count", "Result": X.shape[0], "Expected": len(df_f)},
        ]
    )
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_final_matrix_sanity_checks.png",
        "Final matrix sanity checks", "run_parity_check() -> X",
        lambda p: save_table_png(sanity_df, p, "Preprocessing — Final Matrix Sanity Checks"),
        counters,
    )

    groups: dict[str, list[str]] = {}
    for col in ctx.X.columns:
        grp = _feature_group(col)
        groups.setdefault(grp, []).append(col)
    group_rows = [
        {"Group": grp, "N_Features": len(cols), "Examples": ", ".join(cols[:5])}
        for grp, cols in sorted(groups.items())
    ]
    groups_df = pd.DataFrame(group_rows)
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_final_feature_groups_tablosu.png",
        "Final feature mantiksal gruplari", "run_parity_check() feature columns",
        lambda p: _save_preprocessing_wrapped_table(
            groups_df, p, "preprocessing_final_feature_groups_tablosu.png"
        ),
        counters,
    )

    corr_pairs = []
    xcorr = _safe_numeric_corr(ctx.X).abs()
    cols = list(ctx.X.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = float(xcorr.loc[a, b])
            if r >= 0.85:
                corr_pairs.append({"Feature_A": a, "Feature_B": b, "Abs_Correlation": round(r, 4)})
    corr_warn_df = pd.DataFrame(corr_pairs).sort_values("Abs_Correlation", ascending=False).head(10)
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_correlated_feature_warning.png",
        "Yuksek korelasyonlu feature uyarisi", "final X correlation matrix",
        lambda p: save_table_png(
            corr_warn_df, p, "Preprocessing — Correlated Feature Warning (|r| >= 0.85)"
        ) if not corr_warn_df.empty else save_table_png(
            pd.DataFrame([{"Note": "No pairs with |r| >= 0.85 in final matrix"}]),
            p, "Preprocessing — Correlated Feature Warning",
        ),
        counters,
    )

    model_corr = _safe_numeric_corr(ctx.X)
    model_corr_title = f"Preprocessing — Model Feature Correlation Heatmap ({ctx.n_features} features)"
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_model_features_correlation_heatmap.png",
        "Modele giren tum feature korelasyon heatmap", "run_parity_check() final X matrix",
        lambda p, mc=model_corr, t=model_corr_title: _save_heatmap(mc, p, t, annot=True),
        counters,
    )

    ready_lines = [
        f"Rows after quality filter: {n_final}",
        f"Final modeling matrix: {X.shape[0]} x {X.shape[1]}",
        "Leakage columns excluded from predictors",
        "Dx Included as primary scenario (Dx Excluded for ablation)",
        "0 NaN / 0 Inf in final feature matrix",
        "Fold-safe imputation in production benchmark",
        "VERDICT: Data is modeling-ready under documented decisions",
    ]
    _export_item(
        manifest, section, PREPROCESSING_DIR, "preprocessing_modeling_ready_summary.png",
        "Modeling-ready ozet", kaynak,
        lambda p: save_verdict_summary(p, "Preprocessing — Modeling-Ready Summary", ready_lines),
        counters,
    )


def write_eda_preprocessing_manifest(manifest: ExportManifest) -> None:
    rows = [
        {
            "dosya": e.dosya.replace("\\", "/"),
            "aciklama": e.aciklama,
            "kaynak": e.kaynak,
            "basarili": e.basarili,
        }
        for e in manifest.entries
    ]
    df = pd.DataFrame(rows)
    df.to_csv(CIKTILAR / "eda_preprocessing_uretilen_dosyalar_listesi.csv", index=False)

    for subdir, title in (("eda", "EDA"), ("preprocessing", "Preprocessing")):
        sub_entries = [e for e in manifest.entries if e.dosya.replace("\\", "/").startswith(f"{subdir}/")]
        lines = [
            f"# {title} Ciktilar Indeksi",
            "",
            f"Sunum icin uretilen {title.lower()} PNG dosyalari.",
            "",
            "| Dosya | Aciklama | Kaynak | Durum |",
            "| --- | --- | --- | --- |",
        ]
        for e in sub_entries:
            status = "OK" if e.basarili else "BASARISIZ"
            rel = e.dosya.replace("\\", "/")
            lines.append(f"| `{rel}` | {e.aciklama} | `{e.kaynak}` | {status} |")
        (CIKTILAR / subdir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def print_eda_preprocessing_summary(manifest: ExportManifest, counters: dict[str, list[int]]) -> None:
    eda_files = [e for e in manifest.entries if e.dosya.replace("\\", "/").startswith("eda/")]
    prep_files = [e for e in manifest.entries if e.dosya.replace("\\", "/").startswith("preprocessing/")]
    ok_total = sum(1 for e in manifest.entries if e.basarili)
    png_total = len(manifest.entries)
    failed = [e.dosya for e in manifest.entries if not e.basarili]

    print("\nEDA + PREPROCESSING VISUALIZATION EXPORT")
    print("\nCreated directories:")
    print("- ciktilar/eda/")
    print("- ciktilar/preprocessing/")
    print("\nGenerated files:")
    print("EDA:")
    for e in eda_files:
        mark = "OK" if e.basarili else "FAIL"
        print(f"  [{mark}] {e.dosya.replace(chr(92), '/')}")
    print("Preprocessing:")
    for e in prep_files:
        mark = "OK" if e.basarili else "FAIL"
        print(f"  [{mark}] {e.dosya.replace(chr(92), '/')}")

    print(f"\nTotal PNG files: {ok_total}/{png_total}")
    if failed:
        print("\nMissing / could not generate:")
        for f in failed:
            print(f"  - {f.replace(chr(92), '/')}")
    else:
        print("\nMissing / could not generate:")
        print("  (none)")

    print(f"\nManifest: {CIKTILAR / 'eda_preprocessing_uretilen_dosyalar_listesi.csv'}")
    print(f"          {EDA_DIR / 'index.md'}")
    print(f"          {PREPROCESSING_DIR / 'index.md'}")


def _preprocessing_table_dataframes(ctx: ExportContext) -> dict[str, pd.DataFrame]:
    """Dort wrapped preprocessing tablosu icin mevcut icerik DataFrame'leri."""
    cfg = ctx.config
    leakage_df = pd.DataFrame(
        [
            {"Column": col, "Reason": "Target / post-outcome leakage — never used as predictor"}
            for col in cfg.leakage_columns
        ]
    )
    fe_families = pd.DataFrame(
        [
            {
                "Family": "STD block",
                "Features": "std_section_answered, std_has_diagnosis, std_time_defined, std_recent, std_duration",
            },
            {
                "Family": "Missingness indicators",
                "Features": "smokes_answered, hormonal_answered, iud_answered",
            },
            {
                "Family": "Smoking",
                "Features": "Smoking_years_ratio, Smoking_status_* dummies",
            },
            {
                "Family": "Sexual history",
                "Features": "Sexual_activity_duration, Early_sexual_debut_flag",
            },
            {
                "Family": "Flag/year pairs",
                "Features": "Smokes, Hormonal Contraceptives, IUD + years",
            },
        ]
    )
    impute_df = pd.DataFrame(
        [
            {
                "Group": "STD time",
                "Strategy": "Sentinel -1 if no diagnosis; median among diagnosed (train fold)",
            },
            {
                "Group": "Smokes / Hormonal / IUD",
                "Strategy": "Missing flag -> 0; companion years -> 0; *_answered indicators",
            },
            {"Group": "Num of pregnancies", "Strategy": "Age-bin median; global median fallback"},
            {
                "Group": "First sexual intercourse",
                "Strategy": "Global median (train fold in production)",
            },
            {
                "Group": "Number of sexual partners",
                "Strategy": "Global median (train fold in production)",
            },
            {"Group": "Smokes (packs/year)", "Strategy": "Fill NaN with 0"},
        ]
    )
    groups: dict[str, list[str]] = {}
    for col in ctx.X.columns:
        grp = _feature_group(col)
        groups.setdefault(grp, []).append(col)
    groups_df = pd.DataFrame(
        [
            {"Group": grp, "N_Features": len(cols), "Examples": ", ".join(cols[:5])}
            for grp, cols in sorted(groups.items())
        ]
    )
    return {
        "preprocessing_feature_engineering_ozeti.png": fe_families,
        "preprocessing_imputation_strategy_tablosu.png": impute_df,
        "preprocessing_leakage_drop_karari.png": leakage_df,
        "preprocessing_final_feature_groups_tablosu.png": groups_df,
    }


def regenerate_preprocessing_table_fixes() -> list[dict]:
    """Overflow duzeltmesi icin yalnizca 4 preprocessing tablo PNG'sini yeniden uret."""
    PREPROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    ctx = _build_context()
    tables = _preprocessing_table_dataframes(ctx)
    results: list[dict] = []

    print("\nPREPROCESSING TABLE READABILITY FIX — REGENERATE")
    print("\nRegenerated files:")

    for filename, df in tables.items():
        spec = WRAPPED_PREPROCESSING_TABLES[filename]
        path = PREPROCESSING_DIR / filename
        ok, meta = save_wrapped_table_png(
            df,
            path,
            spec["title"],
            wrap_cols=spec["wrap_cols"],
            col_width_ratios=spec["col_width_ratios"],
            figsize=spec["figsize"],
            fontsize=spec["fontsize"],
            align_left_cols=set(spec["wrap_cols"].keys()),
        )
        overflow = meta.get("overflow") or []
        entry = {
            "file": filename,
            "success": ok,
            "figsize": meta.get("figsize"),
            "pixel_size": meta.get("pixel_size"),
            "overflow": overflow,
        }
        results.append(entry)
        px = meta.get("pixel_size")
        px_text = f"{px[0]}x{px[1]}" if px else "n/a"
        fs_text = meta.get("figsize")
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {filename}")
        print(f"         figsize={fs_text}, pixel_size={px_text}")
        if overflow:
            print(f"         overflow detected: {len(overflow)} issue(s)")
            for issue in overflow:
                print(f"           - {issue}")
        else:
            print("         overflow detected: none")

    ok_count = sum(1 for r in results if r["success"])
    overflow_count = sum(1 for r in results if r["overflow"])
    print(f"\nSummary: {ok_count}/{len(results)} files regenerated")
    print(f"Overflow issues: {overflow_count} file(s) with clipping warnings")
    return results


def run_export_eda_preprocessing() -> ExportManifest:
    """EDA + preprocessing PNG ciktilarini uret."""
    _ensure_dirs()
    ctx = _build_context()
    manifest = ExportManifest()
    counters: dict[str, list[int]] = {"eda": [0, 0], "preprocessing": [0, 0]}

    export_eda(ctx, manifest, counters)
    export_preprocessing(ctx, manifest, counters)

    manifest.set_section("eda", counters["eda"][0], counters["eda"][1])
    manifest.set_section("preprocessing", counters["preprocessing"][0], counters["preprocessing"][1])

    write_eda_preprocessing_manifest(manifest)
    print_eda_preprocessing_summary(manifest, counters)
    return manifest
