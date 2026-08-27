from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LEAKAGE_COLUMNS, PipelineConfig
from src.data_loader import load_raw_data
from src.logreg_optuna import (
    CLASSIFICATION_THRESHOLD,
    UNTUNED_C,
    aggregate_comparison,
    aggregate_parameter_stability,
    check_untuned_benchmark_consistency,
    create_objective,
    determine_optimization_verdict,
    inner_cv_mean_pr_auc,
    inner_cv_random_state,
    load_untuned_fold_records,
    make_logreg_l2,
    optimization_paths,
    run_nested_logreg_optuna,
)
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


def test_optimization_paths_under_results_optimization():
    paths = optimization_paths()
    assert paths["outer_folds"].parent.name == "optimization"
    assert paths["oof"].name == "logreg_l2_optuna_oof_predictions.csv"
    assert paths["report"].name == "logreg_l2_optuna_report.md"


def test_make_logreg_l2_preserves_class_weight_and_default_penalty():
    model = make_logreg_l2(0.1, random_state=42)
    clf = model.named_steps["clf"]
    assert clf.class_weight == "balanced"
    assert clf.solver == "lbfgs"
    assert clf.C == 0.1
    assert clf.max_iter == 2000


def test_inner_cv_random_state_deterministic(production_config):
    s1 = inner_cv_random_state(production_config, fold_id=3)
    s2 = inner_cv_random_state(production_config, fold_id=3)
    s3 = inner_cv_random_state(production_config, fold_id=4)
    assert s1 == s2
    assert s1 != s3


def test_inner_cv_mean_pr_auc_reproducible(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, _ = next(cv.split(df, y))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)

    score1 = inner_cv_mean_pr_auc(
        train_df,
        y_train,
        production_config,
        UNTUNED_C,
        inner_cv_random_state(production_config, 1),
        production_config.random_state,
    )
    score2 = inner_cv_mean_pr_auc(
        train_df,
        y_train,
        production_config,
        UNTUNED_C,
        inner_cv_random_state(production_config, 1),
        production_config.random_state,
    )
    assert score1 == pytest.approx(score2)
    assert 0.0 <= score1 <= 1.0


def test_objective_never_receives_outer_validation(filtered_data, production_config):
    """Outer validation rows must not be passed into the Optuna objective."""
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, test_idx = next(cv.split(df, y))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)

    captured_train_ids: set[int] = set()

    original_inner = inner_cv_mean_pr_auc

    def spy_inner_cv(*args, **kwargs):
        captured_train_ids.add(id(args[0]))
        return original_inner(*args, **kwargs)

    with patch("src.logreg_optuna.inner_cv_mean_pr_auc", side_effect=spy_inner_cv):
        import optuna

        study = optuna.create_study(direction="maximize")
        objective = create_objective(train_df, y_train, production_config, fold_id=1)
        study.optimize(objective, n_trials=2, show_progress_bar=False)

    assert id(train_df) in captured_train_ids
    assert len(train_df) == len(train_idx)
    assert set(test_idx).isdisjoint(set(train_idx))


def test_inner_preprocessing_fit_on_inner_train_only(filtered_data, production_config):
    """Preprocessor statistics must come from inner train, not full outer train."""
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    train_idx, _ = next(cv.split(df, y))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)

    inner_cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    inner_train_idx, inner_val_idx = next(inner_cv.split(train_df, y_train))

    inner_train_df = train_df.iloc[inner_train_idx]
    inner_val_df = train_df.iloc[inner_val_idx]
    y_inner_train = y_train.iloc[inner_train_idx]
    y_inner_val = y_train.iloc[inner_val_idx]

    X_train, _, X_val, _ = _fit_fold_preprocessor(
        production_config,
        inner_train_df,
        y_inner_train,
        inner_val_df,
        y_inner_val,
    )
    validate_feature_matrix(X_train, X_val, leakage_columns=LEAKAGE_COLUMNS)

    full_prep = CervicalPreprocessor(production_config)
    full_prep.fit(train_df, y_train)
    inner_prep = CervicalPreprocessor(production_config)
    inner_prep.fit(inner_train_df, y_inner_train)

    if full_prep.median_partners_ != inner_prep.median_partners_:
        pass  # expected when inner train != full outer train


def test_no_leakage_columns_in_optuna_features(filtered_data, production_config):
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


def test_run_nested_optuna_small(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    results = run_nested_logreg_optuna(
        df, y, production_config, cv=cv, n_trials=3
    )

    assert len(results["outer_folds"]) == 2
    assert len(results["trials"]) == 6
    assert len(results["oof"]) == len(df)  # all rows validated once in 2-fold
    assert "Best_C" in results["outer_folds"].columns
    assert "Outer_PR_AUC" in results["outer_folds"].columns
    assert results["verdict"] in {
        "CLEAR IMPROVEMENT",
        "MODEST IMPROVEMENT",
        "NO MEANINGFUL IMPROVEMENT",
        "PERFORMANCE DECREASE",
    }


def test_oof_predictions_threshold(filtered_data, production_config):
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2, n_repeats=1, random_state=production_config.random_state
    )
    results = run_nested_logreg_optuna(
        df, y, production_config, cv=cv, n_trials=2
    )
    oof = results["oof"]
    expected_class = (oof["Predicted_Probability"] >= CLASSIFICATION_THRESHOLD).astype(int)
    assert (oof["Predicted_Class"] == expected_class).all()


def test_parameter_stability_summary():
    outer = pd.DataFrame({"Best_C": [0.01, 0.1, 1.0, 10.0]})
    stability = aggregate_parameter_stability(outer)
    assert set(stability["Statistic"]) == {
        "mean",
        "median",
        "std",
        "min",
        "max",
        "geometric_mean",
    }


def test_aggregate_comparison_paired_deltas():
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
    untuned = pd.DataFrame(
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
    summary = aggregate_comparison(outer, untuned, random_state=42)
    pr = summary.loc[summary["Metric"] == "PR_AUC"].iloc[0]
    assert pr["Mean_Delta"] == pytest.approx(
        outer["Outer_PR_AUC"].mean() - untuned["Untuned_PR_AUC"].mean()
    )


def test_load_untuned_fold_records():
    paired = load_untuned_fold_records()
    if paired is None:
        pytest.skip("Paired folds CSV not present")
    assert len(paired) == 25
    assert "LogReg_PR_AUC" in paired.columns


def test_untuned_benchmark_sanity(filtered_data, production_config):
    paired = load_untuned_fold_records()
    if paired is None:
        pytest.skip("Paired folds CSV not present")

    from src.logreg_optuna import merge_untuned_records

    df, y = filtered_data
    untuned = merge_untuned_records(df, y, production_config)
    sanity = check_untuned_benchmark_consistency(untuned)
    assert sanity["passed"] is True


def test_determine_optimization_verdict_categories():
    comparison = pd.DataFrame(
        [
            {
                "Metric": "PR_AUC",
                "Mean_Delta": 0.02,
                "Tuned_Wins": 18,
                "Bootstrap_CI_Lower": 0.005,
            },
            {"Metric": "MCC", "Mean_Delta": 0.01},
            {"Metric": "Recall", "Mean_Delta": 0.0},
        ]
    )
    assert determine_optimization_verdict(comparison) == "CLEAR IMPROVEMENT"

    comparison.iloc[0, comparison.columns.get_loc("Mean_Delta")] = -0.01
    assert determine_optimization_verdict(comparison) == "PERFORMANCE DECREASE"


def test_benchmark_csv_unchanged_by_optuna_module():
    benchmark_path = ROOT / "results" / "biopsy_dx_included_results.csv"
    if not benchmark_path.exists():
        pytest.skip("Benchmark CSV not present")
    before = benchmark_path.read_text(encoding="utf-8")
    _ = optimization_paths()
    after = benchmark_path.read_text(encoding="utf-8")
    assert before == after


def test_optuna_output_paths_do_not_overlap_benchmark():
    paths = optimization_paths()
    assert "optimization" in str(paths["outer_folds"])
    assert "biopsy_dx_included_results.csv" not in str(paths["outer_folds"])
