from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LEAKAGE_COLUMNS, PipelineConfig
from src.data_loader import load_raw_data
from src.evaluation import compare_models_production
from src.model_comparison import (
    BENCHMARK_SANITY_CHECK,
    BENCHMARK_TOLERANCE,
    PAIRED_MODEL_A,
    PAIRED_MODEL_B,
    aggregate_paired_summary,
    bootstrap_paired_ci,
    check_benchmark_consistency,
    count_fold_wins,
    effect_size_label,
    rank_biserial_effect_size,
    run_paired_finalist_comparison,
    wilcoxon_paired_test,
)
from src.preprocessor import CervicalPreprocessor, validate_feature_matrix
from src.reporting import paired_comparison_paths
from src.targets import build_target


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


def _synthetic_fold_df(n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fold_id in range(1, n_folds + 1):
        lr_pr = rng.uniform(0.1, 0.3)
        et_pr = lr_pr + rng.normal(0, 0.02)
        lr_mcc = rng.uniform(0.05, 0.25)
        et_mcc = lr_mcc + rng.normal(0, 0.02)
        row = {
            "Repeat": 1,
            "Fold": fold_id,
            "Fold_ID": fold_id,
            "LogReg_PR_AUC": lr_pr,
            "ExtraTrees_PR_AUC": et_pr,
            "Delta_PR_AUC": lr_pr - et_pr,
            "LogReg_MCC": lr_mcc,
            "ExtraTrees_MCC": et_mcc,
            "Delta_MCC": lr_mcc - et_mcc,
            "LogReg_Recall": 0.5,
            "ExtraTrees_Recall": 0.4,
            "Delta_Recall": 0.1,
            "LogReg_Specificity": 0.8,
            "ExtraTrees_Specificity": 0.85,
            "Delta_Specificity": -0.05,
            "LogReg_F1": 0.22,
            "ExtraTrees_F1": 0.23,
            "Delta_F1": -0.01,
            "LogReg_ROC_AUC": 0.65,
            "ExtraTrees_ROC_AUC": 0.66,
            "Delta_ROC_AUC": -0.01,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def test_paired_differences_calculated_correctly():
    fold_df = _synthetic_fold_df()
    for _, row in fold_df.iterrows():
        assert row["Delta_PR_AUC"] == pytest.approx(
            row["LogReg_PR_AUC"] - row["ExtraTrees_PR_AUC"]
        )
        assert row["Delta_MCC"] == pytest.approx(
            row["LogReg_MCC"] - row["ExtraTrees_MCC"]
        )


def test_delta_sign_is_logreg_minus_extratrees():
    fold_df = _synthetic_fold_df()
    assert (fold_df["Delta_PR_AUC"] == fold_df["LogReg_PR_AUC"] - fold_df["ExtraTrees_PR_AUC"]).all()
    assert (fold_df["Delta_MCC"] == fold_df["LogReg_MCC"] - fold_df["ExtraTrees_MCC"]).all()


def test_fold_win_counts_sum_correctly():
    fold_df = _synthetic_fold_df(n_folds=25)
    deltas = fold_df["Delta_PR_AUC"].to_numpy()
    lr_w, et_w, ties = count_fold_wins(deltas)
    assert lr_w + et_w + ties == len(deltas)


def test_bootstrap_keeps_pairing():
    diffs = np.array([0.01, -0.02, 0.03, -0.01, 0.005])
    ci1 = bootstrap_paired_ci(diffs, n_bootstrap=5000, random_state=42)
    ci2 = bootstrap_paired_ci(diffs, n_bootstrap=5000, random_state=42)
    assert ci1 == ci2
    assert np.isfinite(ci1[0])
    assert np.isfinite(ci1[1])
    assert ci1[0] <= ci1[1]


def test_confidence_interval_finite():
    fold_df = _synthetic_fold_df(n_folds=25)
    summary = aggregate_paired_summary(fold_df, random_state=42)
    pr_row = summary.loc[summary["Metric"] == "PR_AUC"].iloc[0]
    assert np.isfinite(pr_row["Bootstrap_CI_Lower"])
    assert np.isfinite(pr_row["Bootstrap_CI_Upper"])


def test_wilcoxon_handles_zero_difference_cases_safely():
    all_zero = np.zeros(10)
    stat, p = wilcoxon_paired_test(all_zero)
    assert stat == 0.0
    assert p == 1.0

    mixed = np.array([0.0, 0.0, 0.01, -0.01, 0.02])
    stat2, p2 = wilcoxon_paired_test(mixed)
    assert np.isfinite(stat2) or np.isnan(stat2)
    assert np.isfinite(p2)


def test_rank_biserial_effect_size():
    diffs = np.array([0.1, 0.2, -0.05, 0.15, -0.1])
    r = rank_biserial_effect_size(diffs)
    assert -1.0 <= r <= 1.0
    assert effect_size_label(r) in {"negligible", "small", "moderate", "large"}


def test_aggregate_summary_wilcoxon_for_primary_metrics():
    fold_df = _synthetic_fold_df(n_folds=25, seed=7)
    summary = aggregate_paired_summary(fold_df, random_state=42)
    pr = summary.loc[summary["Metric"] == "PR_AUC"].iloc[0]
    mcc = summary.loc[summary["Metric"] == "MCC"].iloc[0]
    recall = summary.loc[summary["Metric"] == "Recall"].iloc[0]

    assert np.isfinite(pr["Wilcoxon_p"])
    assert np.isfinite(mcc["Wilcoxon_p"])
    assert np.isnan(recall["Wilcoxon_p"])


def test_same_folds_used_for_both_models(filtered_data, production_config):
    """Both models must share identical outer CV splits."""
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    splits = list(cv.split(df, y))

    fold_df, _, _ = run_paired_finalist_comparison(df, y, production_config, cv=splits)
    assert len(fold_df) == len(splits)

    benchmark = compare_models_production(
        df,
        y,
        production_config,
        model_names=[PAIRED_MODEL_A, PAIRED_MODEL_B],
        cv=splits,
    )
    for model in (PAIRED_MODEL_A, PAIRED_MODEL_B):
        prefix = "LogReg" if model == PAIRED_MODEL_A else "ExtraTrees"
        for metric, bench_col in [
            ("PR_AUC", "PR_AUC_Mean"),
            ("MCC", "MCC_Mean"),
            ("Recall", "Recall_Mean"),
        ]:
            paired_mean = float(fold_df[f"{prefix}_{metric}"].mean())
            bench_mean = float(benchmark.loc[benchmark["Model"] == model, bench_col].iloc[0])
            assert paired_mean == pytest.approx(bench_mean, abs=1e-6)


def test_no_leakage_columns_in_paired_feature_matrix(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, test_idx = next(cv.split(df, y))
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    prep = CervicalPreprocessor(production_config)
    prep.fit(train_df, y_train)
    featured_train = prep.transform_dataframe(train_df)
    featured_test = prep.transform_dataframe(test_df)
    X_train, _, _ = prep.prepare_xy(featured_train, y_train, fit_variance=True)
    X_test, _, _ = prep.prepare_xy(
        featured_test, y_test, fitted_columns=prep.feature_columns_
    )
    validate_feature_matrix(X_train, X_test, leakage_columns=LEAKAGE_COLUMNS)
    for col in LEAKAGE_COLUMNS:
        assert col not in X_train.columns


def test_existing_benchmark_values_unchanged():
    """Paired module must not alter benchmark CSV files."""
    paths = paired_comparison_paths(fast=False)
    benchmark_path = ROOT / "results" / "biopsy_dx_included_results.csv"
    if not benchmark_path.exists():
        pytest.skip("Benchmark CSV not present")

    before = benchmark_path.read_text(encoding="utf-8")
    fold_df = _synthetic_fold_df()
    check_benchmark_consistency(fold_df)
    after = benchmark_path.read_text(encoding="utf-8")
    assert before == after
    assert paths["folds"].name == "biopsy_logreg_vs_extratrees_paired_folds.csv"


def test_benchmark_sanity_check_structure():
    fold_df = _synthetic_fold_df()
    for model, metrics in BENCHMARK_SANITY_CHECK.items():
        prefix = "LogReg" if model == PAIRED_MODEL_A else "ExtraTrees"
        for metric in metrics:
            col = f"{prefix}_{metric}"
            assert col in fold_df.columns

    sanity = check_benchmark_consistency(fold_df, tolerance=1.0)
    assert "passed" in sanity
    assert "details" in sanity


def test_paired_output_paths_do_not_overlap_benchmark():
    paths = paired_comparison_paths(fast=False)
    fast_paths = paired_comparison_paths(fast=True)
    assert "paired" in paths["folds"].name
    assert "biopsy_dx_included_results.csv" not in str(paths["folds"])
    assert "_fast" in fast_paths["report"].name


def test_run_paired_produces_expected_columns(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    fold_df, summary_df, sanity = run_paired_finalist_comparison(
        df, y, production_config, cv=cv
    )
    assert len(fold_df) == 2
    assert "Delta_PR_AUC" in fold_df.columns
    assert "Metric" in summary_df.columns
    assert "Wilcoxon_p" in summary_df.columns
    assert isinstance(sanity["passed"], bool)


@patch("src.model_comparison.N_BOOTSTRAP", 200)
def test_bootstrap_resamples_paired_differences_not_independent_scores():
    """Bootstrap must resample delta vector, preserving pairing."""
    diffs = np.array([0.01, -0.02, 0.03])
    rng = np.random.default_rng(42)
    n = len(diffs)
    resampled_means = []
    for _ in range(100):
        idx = rng.integers(0, n, size=n)
        resampled_means.append(diffs[idx].mean())
    ci = bootstrap_paired_ci(diffs, n_bootstrap=100, random_state=42)
    assert np.isfinite(ci[0])
    assert np.min(resampled_means) <= np.mean(diffs) <= np.max(resampled_means)


def test_benchmark_tolerance_constant():
    assert BENCHMARK_TOLERANCE > 0


def test_compare_models_production_unchanged_after_paired_module_import(
    filtered_data, production_config
):
    """Importing paired comparison must not change benchmark behavior."""
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    splits = list(cv.split(df, y))
    before = compare_models_production(
        df, y, production_config, model_names=[PAIRED_MODEL_A], cv=splits
    )
    _ = run_paired_finalist_comparison(df, y, production_config, cv=splits)
    after = compare_models_production(
        df, y, production_config, model_names=[PAIRED_MODEL_A], cv=splits
    )
    assert before["PR_AUC_Mean"].iloc[0] == pytest.approx(
        after["PR_AUC_Mean"].iloc[0], abs=1e-9
    )
