from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PipelineConfig
from src.preprocessor import CervicalPreprocessor
from src.targets import build_target

from .constants import FALLBACK_PRIMARY_METRICS


def _candidate_data_paths() -> list[Path]:
    return [
        Path.home() / "AppData" / "LocalLow" / "Temp",
        Path.home() / "Downloads",
        Path.cwd(),
    ]


@st.cache_data(show_spinner=False)
def find_local_dataset_path() -> str | None:
    patterns = [
        "risk_factors_cervical_cancer*.csv",
        "*cervical*cancer*.csv",
    ]
    for base in _candidate_data_paths():
        if not base.exists():
            continue
        for pattern in patterns:
            matches = sorted(base.glob(pattern))
            if matches:
                return str(matches[0])
    return None


@st.cache_data(show_spinner=False)
def load_local_dataset() -> pd.DataFrame:
    path = find_local_dataset_path()
    if path is None:
        raise FileNotFoundError("Local UCI cervical CSV not found.")
    df = pd.read_csv(path, na_values=["?"])
    return df.apply(pd.to_numeric, errors="coerce")


@st.cache_data(show_spinner=False)
def dataset_snapshot() -> dict:
    fallback = {
        "rows": 856,
        "positives": 55,
        "positive_ratio": 55 / 856,
        "cv_text": "5x5 RepeatedStratifiedKFold (25 outer folds)",
        "feature_count": 40,
        "used_fallback": True,
    }
    try:
        df = load_local_dataset()
        cfg = PipelineConfig.from_yaml(mode="production", exclude_dx_columns=False)
        prep = CervicalPreprocessor(cfg)
        df_filtered = prep._quality_filter(df)
        y = build_target(df_filtered, cfg)
        prep.fit(df_filtered)
        featured = prep.transform_dataframe(df_filtered)
        X, _, _ = prep.prepare_xy(featured, y, fit_variance=True)
        return {
            "rows": int(len(df_filtered)),
            "positives": int(y.sum()),
            "positive_ratio": float(y.mean()),
            "cv_text": "5x5 RepeatedStratifiedKFold (25 outer folds)",
            "feature_count": int(X.shape[1]),
            "used_fallback": False,
        }
    except Exception as exc:
        print(f"[dashboard:data_loader] snapshot fallback: {exc}")
        return fallback


@st.cache_data(show_spinner=False)
def get_primary_metrics_fallback() -> dict:
    return FALLBACK_PRIMARY_METRICS.copy()
