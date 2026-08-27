from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .constants import FALLBACK_PRIMARY_METRICS, PRIMARY_MODEL, RESULTS_DIR


def _safe_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[dashboard:result_loader] missing file: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(f"[dashboard:result_loader] failed to read {path}: {exc}")
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_benchmark_results() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "biopsy_dx_included_results.csv")


@st.cache_data(show_spinner=False)
def load_optuna_comparison() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "optimization" / "logreg_l2_optuna_comparison.csv")


@st.cache_data(show_spinner=False)
def load_optuna_outer_folds() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "optimization" / "logreg_l2_optuna_outer_folds.csv")


@st.cache_data(show_spinner=False)
def load_flaml_vs_logreg() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "flaml" / "flaml_vs_logreg_comparison.csv")


@st.cache_data(show_spinner=False)
def load_flaml_paired() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "flaml" / "flaml_paired_comparison.csv")


@st.cache_data(show_spinner=False)
def load_flaml_frequency() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "flaml" / "flaml_model_selection_frequency.csv")


@st.cache_data(show_spinner=False)
def load_shap_global() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_shap_global.csv")


@st.cache_data(show_spinner=False)
def load_shap_records() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_shap_records.csv")


@st.cache_data(show_spinner=False)
def load_coefficients() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_coefficients.csv")


@st.cache_data(show_spinner=False)
def load_coeff_stability() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_coefficient_stability.csv")


@st.cache_data(show_spinner=False)
def load_shap_vs_coef() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_shap_vs_coefficients.csv")


@st.cache_data(show_spinner=False)
def load_false_negative_shap() -> pd.DataFrame:
    return _safe_csv(RESULTS_DIR / "explainability" / "logreg_l2_false_negative_shap.csv")


def extract_primary_metrics(benchmark_df: pd.DataFrame) -> dict:
    if benchmark_df.empty:
        return FALLBACK_PRIMARY_METRICS.copy()
    row = benchmark_df.loc[benchmark_df["Model"] == PRIMARY_MODEL]
    if row.empty:
        return FALLBACK_PRIMARY_METRICS.copy()
    series = row.iloc[0]
    data = {}
    for key in FALLBACK_PRIMARY_METRICS:
        data[key] = float(series.get(key, FALLBACK_PRIMARY_METRICS[key]))
    return data
