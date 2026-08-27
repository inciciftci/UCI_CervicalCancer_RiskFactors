from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LEAKAGE_COLUMNS, PipelineConfig
from src.data_loader import load_raw_data
from src.flaml_challenger import (
    CLASSIFICATION_THRESHOLD,
    FoldSafeRandomForestEstimator,
    IndexProxyModel,
    aggregate_model_selection_frequency,
    aggregate_paired_comparison,
    determine_flaml_verdict,
    flaml_paths,
    flaml_pr_auc_metric,
    resolve_estimator_list,
    run_nested_flaml_challenger,
    set_flaml_fold_context,
    clear_flaml_fold_context,
)
from src.logreg_optuna import load_untuned_fold_records, merge_untuned_records
from src.preprocessor import CervicalPreprocessor, validate_feature_matrix
from src.targets import build_target
from src.threshold_tuning import _fit_fold_preprocessor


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


def test_flaml_paths_under_results_flaml():
    paths = flaml_paths()
    assert paths["outer_folds"].parent.name == "flaml"
    assert paths["oof"].name == "flaml_oof_predictions.csv"
    assert paths["report"].name == "flaml_report.md"


def test_resolve_estimator_list_includes_core_families():
    est = resolve_estimator_list()
    assert "lgbm" in est
    assert "xgboost" in est
    assert "rf" in est
    assert "extra_tree" in est


def test_flaml_pr_auc_metric_returns_one_minus_ap():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])
    estimator = MagicMock()
    estimator.predict_proba.return_value = proba

    loss, metrics = flaml_pr_auc_metric(
        np.arange(4).reshape(-1, 1),
        y_true,
        estimator,
        [0, 1],
        np.arange(4).reshape(-1, 1),
        y_true,
    )
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert loss == pytest.approx(1.0 - metrics["pr_auc"])


def test_foldsafe_rf_fit_uses_inner_train_only(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, _ = next(cv.split(df, y))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)

    set_flaml_fold_context(train_df, y_train, production_config, 42)
    try:
        est = FoldSafeRandomForestEstimator(task="binary", n_estimators=4, max_leaves=4)
        inner_train_idx = np.array([0, 1, 2, 3, 4])
        X_inner = inner_train_idx.reshape(-1, 1).astype(float)
        y_inner = y_train.iloc[inner_train_idx]
        est.fit(X_inner, y_inner)
        assert est._model is not None
        proba = est.predict_proba(np.array([[5.0]]))
        assert proba.shape == (1, 2)
        assert np.isfinite(proba).all()
        assert (proba >= 0).all() and (proba <= 1).all()
    finally:
        clear_flaml_fold_context()


def test_no_leakage_columns_in_flaml_outer_eval(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, test_idx = next(cv.split(df, y))
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    X_train, _, X_test, _ = _fit_fold_preprocessor(
        production_config, train_df, y_train, test_df, y_test
    )
    validate_feature_matrix(X_train, X_test, leakage_columns=LEAKAGE_COLUMNS)
    for col in LEAKAGE_COLUMNS:
        assert col not in X_train.columns


def test_run_nested_flaml_small(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    results = run_nested_flaml_challenger(
        df,
        y,
        production_config,
        cv=cv,
        time_budget=10,
        fast=False,
    )

    assert len(results["outer_folds"]) == 2
    assert len(results["oof"]) == len(df)
    assert "Best_Estimator" in results["outer_folds"].columns
    assert "Outer_PR_AUC" in results["outer_folds"].columns
    assert results["verdict"] in {
        "CLEAR IMPROVEMENT",
        "MODERATE IMPROVEMENT",
        "NO MEANINGFUL IMPROVEMENT",
        "PERFORMANCE DECREASE",
    }

    oof = results["oof"]
    expected_class = (oof["Predicted_Probability"] >= CLASSIFICATION_THRESHOLD).astype(int)
    assert (oof["Predicted_Class"] == expected_class).all()
    assert oof["Predicted_Probability"].between(0, 1).all()
    assert np.isfinite(oof["Predicted_Probability"]).all()


def test_oof_probabilities_finite(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    results = run_nested_flaml_challenger(
        df, y, production_config, cv=cv, time_budget=8
    )
    assert np.isfinite(results["outer_folds"].select_dtypes(include=[float]).values).all()


def test_model_selection_frequency():
    outer = pd.DataFrame(
        {
            "Fold_ID": [1, 2, 3, 4],
            "Best_Estimator": ["lgbm", "lgbm", "rf", "lgbm"],
            "Outer_PR_AUC": [0.2, 0.21, 0.19, 0.22],
        }
    )
    freq = aggregate_model_selection_frequency(outer)
    lgbm_row = freq.loc[freq["Estimator"] == "lgbm"].iloc[0]
    assert int(lgbm_row["N_Selected"]) == 3
    assert lgbm_row["Selection_Rate"] == pytest.approx(0.75)


def test_aggregate_paired_comparison_deltas():
    outer = pd.DataFrame(
        {
            "Fold_ID": [1, 2, 3],
            "Outer_PR_AUC": [0.2, 0.22, 0.21],
            "Outer_MCC": [0.15, 0.16, 0.14],
            "Outer_Recall": [0.5, 0.52, 0.48],
            "Outer_Specificity": [0.8, 0.81, 0.79],
            "Outer_Precision": [0.14, 0.15, 0.13],
            "Outer_F1": [0.22, 0.23, 0.21],
            "Outer_ROC_AUC": [0.65, 0.66, 0.64],
            "Outer_Balanced_Accuracy": [0.64, 0.65, 0.63],
        }
    )
    logreg = pd.DataFrame(
        {
            "Fold_ID": [1, 2, 3],
            "Untuned_PR_AUC": [0.18, 0.19, 0.17],
            "Untuned_MCC": [0.14, 0.15, 0.13],
            "Untuned_Recall": [0.48, 0.49, 0.47],
            "Untuned_Specificity": [0.79, 0.80, 0.78],
            "Untuned_Precision": [0.13, 0.14, 0.12],
            "Untuned_F1": [0.21, 0.22, 0.20],
            "Untuned_ROC_AUC": [0.63, 0.64, 0.62],
            "Untuned_Balanced_Accuracy": [0.62, 0.63, 0.61],
        }
    )
    summary = aggregate_paired_comparison(outer, logreg, random_state=42)
    pr = summary.loc[summary["Metric"] == "PR_AUC"].iloc[0]
    assert pr["Mean_Delta"] == pytest.approx(
        outer["Outer_PR_AUC"].mean() - logreg["Untuned_PR_AUC"].mean()
    )


def test_load_untuned_fold_records_for_flaml():
    paired = load_untuned_fold_records()
    if paired is None:
        pytest.skip("Paired folds CSV not present")
    assert len(paired) == 25
    assert "LogReg_PR_AUC" in paired.columns


def test_untuned_benchmark_sanity_for_flaml(filtered_data, production_config):
    paired = load_untuned_fold_records()
    if paired is None:
        pytest.skip("Paired folds CSV not present")

    df, y = filtered_data
    untuned = merge_untuned_records(df, y, production_config)
    from src.logreg_optuna import check_untuned_benchmark_consistency

    sanity = check_untuned_benchmark_consistency(untuned)
    assert sanity["passed"] is True


def test_determine_flaml_verdict_categories():
    paired = pd.DataFrame(
        [
            {
                "Metric": "PR_AUC",
                "Mean_Delta": 0.02,
                "FLAML_Wins": 18,
                "Bootstrap_CI_Lower": 0.005,
            },
            {"Metric": "MCC", "Mean_Delta": 0.01},
            {"Metric": "Recall", "Mean_Delta": 0.0},
        ]
    )
    assert determine_flaml_verdict(paired) == "CLEAR IMPROVEMENT"

    paired.iloc[0, paired.columns.get_loc("Mean_Delta")] = -0.01
    assert determine_flaml_verdict(paired) == "PERFORMANCE DECREASE"


def test_best_config_json_serializable(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    results = run_nested_flaml_challenger(
        df, y, production_config, cv=cv, time_budget=8
    )
    for cfg in results["outer_folds"]["Best_Config"]:
        parsed = json.loads(cfg)
        assert isinstance(parsed, dict)


def test_flaml_output_paths_do_not_overlap_benchmark():
    paths = flaml_paths()
    assert "flaml" in str(paths["outer_folds"])
    assert "biopsy_dx_included_results.csv" not in str(paths["outer_folds"])
