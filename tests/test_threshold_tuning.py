from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig
from src.data_loader import load_raw_data
from src.evaluation import compare_models_production
from src.preprocessor import CervicalPreprocessor
from src.reporting import threshold_tuning_paths
from src.targets import build_target
from src.threshold_tuning import (
    FINALIST_MODELS,
    aggregate_threshold_summary,
    generate_oof_probabilities,
    get_positive_proba,
    metrics_at_threshold,
    select_threshold,
    threshold_grid,
    tune_threshold_for_finalists,
)


@pytest.fixture
def production_config():
    return PipelineConfig.from_yaml(mode="production")


@pytest.fixture
def filtered_data(production_config):
    df = load_raw_data()
    prep = CervicalPreprocessor(production_config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, production_config)
    return df_filtered, y


def test_threshold_grid_from_config(production_config):
    grid = threshold_grid(production_config)
    assert grid.min() >= production_config.threshold_min - 1e-9
    assert grid.max() <= production_config.threshold_max + 1e-9
    assert len(grid) > 50


def test_get_positive_proba_no_nan():
    from sklearn.dummy import DummyClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    y = np.array([0, 1] * 10)
    model = DummyClassifier(strategy="prior")
    model.fit(X, y)
    proba = get_positive_proba(model, X)
    assert len(proba) == len(y)
    assert np.isfinite(proba).all()


def test_recall_constraint_logic():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # High threshold → low recall; low threshold → high recall
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.45, 0.35, 0.25])
    grid = np.arange(0.05, 0.96, 0.01)

    t, met = select_threshold(y, proba, grid, strategy="recall60_mcc", recall_min=0.60)
    assert met is True
    tuned = metrics_at_threshold(y, proba, t)
    assert tuned["Recall"] >= 0.60
    assert grid.min() <= t <= grid.max()


def test_recall_constraint_fallback():
    y = np.array([0, 0, 0, 0, 0, 0, 0, 1])
    proba = np.array([0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.01])
    grid = np.arange(0.05, 0.96, 0.01)

    t, met = select_threshold(y, proba, grid, strategy="recall60_mcc", recall_min=0.60)
    assert met is False
    assert grid.min() <= t <= grid.max()


def test_max_mcc_and_max_f1_strategies():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    proba = np.array([0.2, 0.3, 0.8, 0.9, 0.4, 0.7, 0.1, 0.85])
    grid = np.arange(0.05, 0.96, 0.05)

    t_mcc, _ = select_threshold(y, proba, grid, strategy="max_mcc")
    t_f1, _ = select_threshold(y, proba, grid, strategy="max_f1")
    assert grid.min() <= t_mcc <= grid.max()
    assert grid.min() <= t_f1 <= grid.max()


def test_delta_metrics_correctly_computed():
    fold_df = pd.DataFrame([
        {
            "Model": "LogReg-L2",
            "Outer_Fold": 1,
            "Selected_Threshold": 0.3,
            "Threshold_Strategy": "recall60_mcc",
            "Recall_Constraint_Met": True,
            "PR_AUC": 0.2,
            "ROC_AUC": 0.65,
            "MCC_Default_050": 0.10,
            "Recall_Default_050": 0.40,
            "Specificity_Default_050": 0.80,
            "Precision_Default_050": 0.15,
            "F1_Default_050": 0.22,
            "MCC_Tuned": 0.18,
            "Recall_Tuned": 0.65,
            "Specificity_Tuned": 0.70,
            "Precision_Tuned": 0.20,
            "F1_Tuned": 0.30,
            "Balanced_Accuracy_Tuned": 0.675,
            "Accuracy_Tuned": 0.75,
        },
        {
            "Model": "LogReg-L2",
            "Outer_Fold": 2,
            "Selected_Threshold": 0.35,
            "Threshold_Strategy": "recall60_mcc",
            "Recall_Constraint_Met": False,
            "PR_AUC": 0.22,
            "ROC_AUC": 0.66,
            "MCC_Default_050": 0.12,
            "Recall_Default_050": 0.45,
            "Specificity_Default_050": 0.78,
            "Precision_Default_050": 0.16,
            "F1_Default_050": 0.24,
            "MCC_Tuned": 0.20,
            "Recall_Tuned": 0.62,
            "Specificity_Tuned": 0.72,
            "Precision_Tuned": 0.21,
            "F1_Tuned": 0.31,
            "Balanced_Accuracy_Tuned": 0.67,
            "Accuracy_Tuned": 0.76,
        },
    ])
    summary = aggregate_threshold_summary(fold_df)
    row = summary.loc[summary["Model"] == "LogReg-L2"].iloc[0]
    assert row["Delta_MCC"] == pytest.approx(0.08, abs=1e-6)
    assert row["Delta_Recall"] == pytest.approx(
        ((0.65 + 0.62) / 2) - ((0.40 + 0.45) / 2), abs=1e-6
    )
    assert row["Recall_Constraint_Success_Rate"] == pytest.approx(0.5)


def test_oof_prediction_length_matches_outer_train(filtered_data, production_config):
    df, y = filtered_data
    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    from src.models import get_model_zoo

    models = get_model_zoo(float(neg_pos), production_config.random_state, model_names=["LogReg-L2"])
    outer_train_idx = np.arange(len(df) // 2)

    oof_proba, y_oof = generate_oof_probabilities(
        df,
        y,
        production_config,
        "LogReg-L2",
        outer_train_idx,
        models,
        production_config.random_state,
    )
    assert len(oof_proba) == len(outer_train_idx)
    assert len(y_oof) == len(outer_train_idx)
    assert np.isfinite(oof_proba).all()


def test_outer_validation_not_used_for_threshold_selection(filtered_data, production_config):
    """Threshold must be chosen from OOF only; patching select_threshold verifies call site."""
    df, y = filtered_data
    cfg = PipelineConfig.from_yaml(
        mode="production",
        cv_n_splits=2,
        cv_n_repeats=1,
        inner_cv_n_splits=2,
    )
    captured_oof_lengths = []
    captured_val_lengths = []

    original_select = select_threshold

    def tracking_select(y_true, proba, grid, strategy="recall60_mcc", recall_min=0.60):
        captured_oof_lengths.append(len(y_true))
        captured_val_lengths.append(len(proba))
        return original_select(y_true, proba, grid, strategy=strategy, recall_min=recall_min)

    with patch("src.threshold_tuning.select_threshold", side_effect=tracking_select):
        fold_df, _ = tune_threshold_for_finalists(
            df,
            y,
            cfg,
            model_names=["LogReg-L2"],
            strategy="recall60_mcc",
        )

    assert not fold_df.empty
    # OOF length should be outer-train size, not full dataset or val size
    for oof_len in captured_oof_lengths:
        assert oof_len < len(df)


def test_existing_benchmark_results_unchanged(filtered_data, production_config, tmp_path):
    cfg = PipelineConfig.from_yaml(
        mode="production",
        cv_n_splits=2,
        cv_n_repeats=1,
    )
    df, y = filtered_data

    before = compare_models_production(
        df, y, cfg, model_names=["LogReg-L2", "ExtraTrees"], dx_mode="included"
    )
    _fold_df, _summary = tune_threshold_for_finalists(
        df, y, cfg, model_names=["LogReg-L2"], strategy="recall60_mcc"
    )
    after = compare_models_production(
        df, y, cfg, model_names=["LogReg-L2", "ExtraTrees"], dx_mode="included"
    )

    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))


def test_threshold_tuning_paths_fast_suffix():
    paths = threshold_tuning_paths(fast=True)
    assert "fast" in paths["folds"].name
    assert "fast" in paths["summary"].name
    assert "fast" in paths["report"].name


def test_finalist_models_constant():
    assert set(FINALIST_MODELS) == {"ExtraTrees", "LogReg-L2", "Stacking"}


def test_threshold_instability_flag():
    fold_df = pd.DataFrame({
        "Model": ["ExtraTrees"] * 3,
        "Selected_Threshold": [0.10, 0.80, 0.50],
        "Recall_Constraint_Met": [True, True, False],
        "PR_AUC": [0.3, 0.3, 0.3],
        "MCC_Default_050": [0.1, 0.1, 0.1],
        "MCC_Tuned": [0.15, 0.15, 0.15],
        "Recall_Default_050": [0.4, 0.4, 0.4],
        "Recall_Tuned": [0.65, 0.65, 0.65],
        "Specificity_Default_050": [0.8, 0.8, 0.8],
        "Specificity_Tuned": [0.7, 0.7, 0.7],
        "Precision_Default_050": [0.2, 0.2, 0.2],
        "Precision_Tuned": [0.25, 0.25, 0.25],
        "F1_Default_050": [0.25, 0.25, 0.25],
        "F1_Tuned": [0.35, 0.35, 0.35],
    })
    summary = aggregate_threshold_summary(fold_df)
    assert summary.iloc[0]["Threshold_Instability_Flag"] == "high threshold instability"
