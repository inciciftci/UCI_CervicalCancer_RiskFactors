from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PipelineConfig
from src.models import get_model_zoo
from src.preprocessor import CervicalPreprocessor
from src.targets import build_target

from .constants import ARTIFACT_DIR, ARTIFACT_PATH
from .data_loader import load_local_dataset


@dataclass
class FinalModelBundle:
    preprocessor: CervicalPreprocessor
    model: object
    feature_columns: list[str]
    column_name_map: dict[str, str]
    source: str

    def transform_raw_to_model_input(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        featured = self.preprocessor.transform_dataframe(raw_df)
        dummy = pd.Series(np.zeros(len(featured), dtype=int))
        X, _, _ = self.preprocessor.prepare_xy(
            featured,
            dummy,
            fitted_columns=self.feature_columns,
        )
        return X.reindex(columns=self.feature_columns, fill_value=0.0)

    def predict_proba_from_raw(self, raw_df: pd.DataFrame) -> np.ndarray:
        X = self.transform_raw_to_model_input(raw_df)
        return self.model.predict_proba(X)[:, 1]


def _train_final_model_bundle() -> FinalModelBundle:
    cfg = PipelineConfig.from_yaml(mode="production", exclude_dx_columns=False)
    df = load_local_dataset()
    preprocessor = CervicalPreprocessor(cfg)
    df_filtered = preprocessor._quality_filter(df)
    y = build_target(df_filtered, cfg)

    preprocessor.fit(df_filtered)
    featured = preprocessor.transform_dataframe(df_filtered)
    X, y_aligned, _ = preprocessor.prepare_xy(featured, y, fit_variance=True)

    neg_pos_ratio = float((y_aligned == 0).sum()) / max(float((y_aligned == 1).sum()), 1.0)
    model = get_model_zoo(neg_pos_ratio, random_state=cfg.random_state)["LogReg-L2"]
    model.fit(X, y_aligned)

    return FinalModelBundle(
        preprocessor=preprocessor,
        model=model,
        feature_columns=list(preprocessor.feature_columns_ or []),
        column_name_map=dict(preprocessor.column_name_map_ or {}),
        source="trained_from_local_csv",
    )


def _save_bundle(bundle: FinalModelBundle, path: Path) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "preprocessor": bundle.preprocessor,
        "model": bundle.model,
        "feature_columns": bundle.feature_columns,
        "column_name_map": bundle.column_name_map,
        "source": bundle.source,
    }
    joblib.dump(payload, path)


def _load_bundle(path: Path) -> FinalModelBundle:
    payload = joblib.load(path)
    bundle = FinalModelBundle(
        preprocessor=payload["preprocessor"],
        model=payload["model"],
        feature_columns=list(payload["feature_columns"]),
        column_name_map=dict(payload["column_name_map"]),
        source=str(payload.get("source", "artifact")),
    )
    bundle.preprocessor.feature_columns_ = bundle.feature_columns
    bundle.preprocessor.column_name_map_ = bundle.column_name_map
    return bundle


@st.cache_resource(show_spinner=False)
def load_or_create_final_model() -> FinalModelBundle | None:
    try:
        if ARTIFACT_PATH.exists():
            return _load_bundle(ARTIFACT_PATH)
        bundle = _train_final_model_bundle()
        _save_bundle(bundle, ARTIFACT_PATH)
        return bundle
    except Exception as exc:
        print(f"[dashboard:model_loader] artifact unavailable: {exc}")
        return None


@st.cache_data(show_spinner=False)
def prediction_sanity_check() -> dict:
    bundle = load_or_create_final_model()
    if bundle is None:
        return {"passed": False, "max_abs_diff": None, "reason": "model unavailable"}
    try:
        df = load_local_dataset()
        sample = bundle.preprocessor._quality_filter(df).head(3).copy()
        # Path A: direct preprocessing + model inference.
        featured = bundle.preprocessor.transform_dataframe(sample)
        dummy = pd.Series(np.zeros(len(featured), dtype=int))
        X_direct, _, _ = bundle.preprocessor.prepare_xy(
            featured,
            dummy,
            fitted_columns=bundle.feature_columns,
        )
        proba_a = bundle.model.predict_proba(X_direct)[:, 1]
        # Path B: dashboard prediction backend helper.
        proba_b = bundle.predict_proba_from_raw(sample)
        max_diff = float(np.max(np.abs(proba_a - proba_b)))
        return {"passed": max_diff < 1e-10, "max_abs_diff": max_diff, "reason": ""}
    except Exception as exc:
        print(f"[dashboard:model_loader] sanity check failed: {exc}")
        return {"passed": False, "max_abs_diff": None, "reason": str(exc)}
