from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LEAKAGE_COLUMNS, PipelineConfig, TARGET_COLUMN
from src.data_loader import load_raw_data
from src.pipeline import run_parity_check
from src.preprocessor import CervicalPreprocessor, validate_feature_matrix
from src.targets import build_target


@pytest.fixture
def production_config():
    return PipelineConfig.from_yaml(mode="production")


@pytest.fixture
def parity_config():
    return PipelineConfig.from_yaml(mode="parity")


@pytest.fixture
def filtered_data(production_config):
    df = load_raw_data()
    prep = CervicalPreprocessor(production_config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, production_config)
    return df_filtered, y


def test_quality_filter_row_count(parity_config):
    df = load_raw_data()
    prep = CervicalPreprocessor(parity_config)
    filtered = prep._quality_filter(df)
    assert len(filtered) == 856


def test_no_leakage_columns_in_features(filtered_data, production_config):
    df, y = filtered_data
    prep = CervicalPreprocessor(production_config)
    prep.fit(df, y)
    featured = prep.transform_dataframe(df)
    X, _, _ = prep.prepare_xy(featured, y, fit_variance=True)

    for col in LEAKAGE_COLUMNS:
        assert col not in X.columns
        clean = col.replace(" ", "_")
        assert not any(c == col or c == clean for c in X.columns)


def test_feature_matrix_finite(filtered_data, production_config):
    df, y = filtered_data
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=production_config.random_state, stratify=y
    )
    y_train = build_target(train_df, production_config)
    y_val = build_target(val_df, production_config)

    prep = CervicalPreprocessor(production_config)
    prep.fit(train_df, y_train)
    featured_train = prep.transform_dataframe(train_df)
    featured_val = prep.transform_dataframe(val_df)

    X_train, _, _ = prep.prepare_xy(featured_train, y_train, fit_variance=True)
    X_val, _, _ = prep.prepare_xy(
        featured_val, y_val, fitted_columns=prep.feature_columns_
    )

    validate_feature_matrix(X_train, X_val, leakage_columns=LEAKAGE_COLUMNS)


def test_std_has_diagnosis_vs_std_time_defined(production_config):
    df = load_raw_data()
    prep = CervicalPreprocessor(production_config)
    std_df = prep._std_block(prep._quality_filter(df))

    has_dx = std_df["std_has_diagnosis"] == 1
    time_defined = std_df["std_time_defined"] == 1
    assert time_defined.sum() <= has_dx.sum()
    assert (time_defined & ~has_dx).sum() == 0


def test_engineered_time_columns_dropped(filtered_data, production_config):
    df, y = filtered_data
    prep = CervicalPreprocessor(production_config)
    featured = prep.transform_dataframe(df)
    for col in production_config.engineered_drop_columns:
        assert col not in featured.columns


def test_answered_features_present(filtered_data, production_config):
    df, y = filtered_data
    prep = CervicalPreprocessor(production_config)
    featured = prep.transform_dataframe(df)
    for col in [
        "std_section_answered",
        "smokes_answered",
        "hormonal_answered",
        "iud_answered",
    ]:
        assert col in featured.columns


def test_parity_row_count(parity_config):
    result = run_parity_check(parity_config)
    assert result["n_rows"] == 856


def test_biopsy_target_only(parity_config):
    result = run_parity_check(parity_config)
    assert TARGET_COLUMN == "Biopsy"
    assert result["n_positive"] > 0


def test_no_missing_in_features(parity_config):
    result = run_parity_check(parity_config)
    assert result["X"].isna().sum().sum() == 0
    assert np.isfinite(result["X"].to_numpy(dtype=float)).all()


def test_dx_exclusion(production_config, filtered_data):
    df, y = filtered_data
    cfg = PipelineConfig.from_yaml(mode="production", exclude_dx_columns=True)
    prep = CervicalPreprocessor(cfg)
    prep.fit(df, y)
    featured = prep.transform_dataframe(df)
    X, _, _ = prep.prepare_xy(featured, y, fit_variance=True)
    for col in cfg.dx_columns:
        assert col not in X.columns


def test_single_row_inference_feature_alignment(filtered_data, production_config):
    """Inference rows must expose the same fitted schema as training (incl. engineered cols)."""
    from src.models import get_model_zoo

    df, y = filtered_data
    prep = CervicalPreprocessor(production_config)
    prep.fit(df, y)
    featured = prep.transform_dataframe(df)
    X_train, y_aligned, _ = prep.prepare_xy(featured, y, fit_variance=True)

    single_row = df.iloc[[0]]
    featured_single = prep.transform_dataframe(single_row)
    dummy = pd.Series([0], dtype=int)
    X_single, _, _ = prep.prepare_xy(
        featured_single, dummy, fitted_columns=prep.feature_columns_
    )

    assert list(X_single.columns) == list(X_train.columns)
    assert "Smoking_status_Sigara_iciyor" in X_single.columns

    neg_pos = float((y_aligned == 0).sum()) / max(float((y_aligned == 1).sum()), 1.0)
    model = get_model_zoo(neg_pos, random_state=production_config.random_state)["LogReg-L2"]
    model.fit(X_train, y_aligned)
    probas = model.predict_proba(X_single)
    assert probas.shape == (1, 2)
