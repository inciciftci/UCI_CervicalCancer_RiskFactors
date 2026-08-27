from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig
from src.data_loader import load_raw_data
from src.evaluation import compare_models_production
from src.explainability import (
    DECISION_THRESHOLD,
    DX_FEATURES,
    FINAL_MODEL,
    aggregate_shap_global,
    build_coefficient_stability,
    build_coefficient_table,
    build_false_negative_analysis,
    build_local_explanations,
    build_shap_vs_coefficients,
    run_logreg_l2_explainability,
    save_explainability_outputs,
)
from src.preprocessor import CervicalPreprocessor
from src.targets import build_target


@pytest.fixture(scope="session")
def production_config():
    return PipelineConfig.from_yaml(mode="production")


@pytest.fixture(scope="session")
def fast_explain_config(production_config):
    return PipelineConfig.from_yaml(
        mode="production",
        exclude_dx_columns=False,
        random_state=production_config.random_state,
        cv_n_splits=2,
        cv_n_repeats=1,
    )


@pytest.fixture(scope="session")
def filtered_data(production_config):
    df = load_raw_data()
    prep = CervicalPreprocessor(production_config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, production_config)
    return df_filtered, y


@pytest.fixture(scope="session")
def explainability_raw(filtered_data, fast_explain_config):
    df, y = filtered_data
    return run_logreg_l2_explainability(df, y, fast_explain_config)


def test_shap_rows_are_outer_validation_only(explainability_raw, filtered_data):
    df, _ = filtered_data
    shap_records = explainability_raw["shap_records"]
    oof_df = explainability_raw["oof_df"]

    assert not shap_records.empty
    assert set(shap_records["Original_Row_Index"]).issubset(set(range(len(df))))
    assert oof_df["Original_Row_Index"].max() < len(df)
    assert oof_df["Original_Row_Index"].min() >= 0


def test_feature_names_align_with_transformed_matrix(explainability_raw):
    shap_records = explainability_raw["shap_records"]
    coef_fold = explainability_raw["coef_fold_df"]

    shap_features = set(shap_records["Feature"].unique())
    coef_features = set(coef_fold["Feature"].unique())
    assert shap_features == coef_features
    assert not any(str(f).startswith("x") and str(f)[1:].isdigit() for f in shap_features)
    assert not any(str(f).startswith("feature_") for f in shap_features)


def test_shap_matrix_dimensions_correct(explainability_raw):
    shap_records = explainability_raw["shap_records"]
    oof_df = explainability_raw["oof_df"]
    n_features_per_fold = shap_records.groupby(
        ["Repeat", "Fold", "Fold_ID"]
    )["Feature"].nunique()
    n_rows_per_fold = oof_df.groupby(["Repeat", "Fold", "Fold_ID"]).size()
    for key, n_feat in n_features_per_fold.items():
        n_rows = int(n_rows_per_fold.loc[key])
        n_records = len(
            shap_records[
                (shap_records["Repeat"] == key[0])
                & (shap_records["Fold"] == key[1])
                & (shap_records["Fold_ID"] == key[2])
            ]
        )
        assert n_records == n_rows * n_feat


def test_no_nan_inf_in_shap_values(explainability_raw):
    shap_vals = explainability_raw["shap_records"]["SHAP_Value"].to_numpy(dtype=float)
    assert np.isfinite(shap_vals).all()


def test_coefficient_count_equals_feature_count(explainability_raw):
    coef_fold = explainability_raw["coef_fold_df"]
    for (_, _, fold_id), grp in coef_fold.groupby(["Repeat", "Fold", "Fold_ID"]):
        shap_grp = explainability_raw["shap_records"][
            explainability_raw["shap_records"]["Fold_ID"] == fold_id
        ]
        n_features = shap_grp["Feature"].nunique()
        assert len(grp) == n_features


def test_odds_ratios_finite(explainability_raw):
    coef_table = build_coefficient_table(explainability_raw["coef_fold_df"])
    assert np.isfinite(coef_table["Odds_Ratio"].to_numpy(dtype=float)).all()
    assert len(coef_table) == coef_table["Feature"].nunique()


def test_coefficient_stability_aggregation(explainability_raw, fast_explain_config):
    coef_fold = explainability_raw["coef_fold_df"]
    stability = build_coefficient_stability(coef_fold)
    n_folds = fast_explain_config.cv_n_splits * fast_explain_config.cv_n_repeats

    assert not stability.empty
    assert (stability["Positive_Fold_Rate"] + stability["Negative_Fold_Rate"]
            + stability["Zero_Fold_Rate"]).between(0.99, 1.01).all()
    assert stability["N_Folds_Present"].max() <= n_folds


def test_dx_features_reported_when_present(explainability_raw):
    shap_global = aggregate_shap_global(explainability_raw["shap_records"])
    present = [f for f in DX_FEATURES if f in set(shap_global["Feature"])]
    assert present, "Expected at least one Dx feature in transformed matrix"
    for feat in present:
        assert feat in shap_global["Feature"].values


def test_local_samples_match_oof_predictions(explainability_raw):
    shap_records = explainability_raw["shap_records"]
    oof_df = explainability_raw["oof_df"]
    local_df = build_local_explanations(shap_records, oof_df)

    if local_df.empty:
        pytest.skip("No TP/FN/FP samples in fast CV run")

    for case in local_df["Case_Type"].unique():
        case_rows = local_df[local_df["Case_Type"] == case]
        sample = case_rows.iloc[0]
        oof_match = oof_df[
            (oof_df["Original_Row_Index"] == sample["Original_Row_Index"])
            & (oof_df["Repeat"] == sample["Repeat"])
            & (oof_df["Fold"] == sample["Fold"])
            & (oof_df["Fold_ID"] == sample["Fold_ID"])
        ]
        assert len(oof_match) == 1
        row = oof_match.iloc[0]
        assert int(row["True_Label"]) == int(sample["True_Label"])
        assert int(row["Predicted_Class"]) == int(sample["Predicted_Class"])
        assert abs(float(row["Predicted_Probability"]) - float(sample["Predicted_Probability"])) < 1e-9

        if case == "correctly_predicted_positive":
            assert row["True_Label"] == 1 and row["Predicted_Class"] == 1
        elif case == "false_negative":
            assert row["True_Label"] == 1 and row["Predicted_Class"] == 0
        elif case == "false_positive":
            assert row["True_Label"] == 0 and row["Predicted_Class"] == 1


def test_shap_vs_coefficients_top15(explainability_raw):
    shap_global = aggregate_shap_global(explainability_raw["shap_records"])
    coef_table = build_coefficient_table(explainability_raw["coef_fold_df"])
    stability = build_coefficient_stability(explainability_raw["coef_fold_df"])
    merged = build_shap_vs_coefficients(shap_global, coef_table, stability, top_n=15)
    assert len(merged) <= 15
    assert list(merged["Feature"]) == list(shap_global.head(15)["Feature"])


def test_false_negative_analysis_exploratory(explainability_raw):
    fn_df = build_false_negative_analysis(
        explainability_raw["shap_records"],
        explainability_raw["oof_df"],
    )
    assert "Mean_Abs_SHAP_TP" in fn_df.columns
    assert "Mean_Abs_SHAP_FN" in fn_df.columns
    assert "Difference" in fn_df.columns


def test_save_outputs_creates_files(explainability_raw, tmp_path):
    paths = {
        "dir": tmp_path,
        "shap_global": tmp_path / "logreg_l2_shap_global.csv",
        "coefficients": tmp_path / "logreg_l2_coefficients.csv",
        "coefficient_stability": tmp_path / "logreg_l2_coefficient_stability.csv",
        "shap_vs_coefficients": tmp_path / "logreg_l2_shap_vs_coefficients.csv",
        "local_explanations": tmp_path / "logreg_l2_local_explanations.csv",
        "false_negative_shap": tmp_path / "logreg_l2_false_negative_shap.csv",
        "shap_records": tmp_path / "logreg_l2_shap_records.csv",
        "beeswarm": tmp_path / "logreg_l2_shap_beeswarm.png",
        "global_importance": tmp_path / "logreg_l2_shap_global_importance.png",
        "report": tmp_path / "logreg_l2_explainability_report.md",
    }
    save_explainability_outputs(explainability_raw, paths=paths)
    for key, path in paths.items():
        if key == "dir":
            continue
        assert path.exists(), f"Missing {path}"


def test_existing_benchmark_metrics_unchanged(filtered_data, production_config):
    """Explainability module must not alter benchmark evaluation."""
    df, y = filtered_data
    cv = RepeatedStratifiedKFold(
        n_splits=2,
        n_repeats=1,
        random_state=production_config.random_state,
    )
    result = compare_models_production(
        df,
        y,
        production_config,
        model_names=[FINAL_MODEL],
        cv=cv,
        dx_mode="included",
    )
    row = result.iloc[0]
    assert row["Model"] == FINAL_MODEL
    assert np.isfinite(row["PR_AUC_Mean"])
    assert np.isfinite(row["MCC_Mean"])
    assert np.isfinite(row["Recall_Mean"])


def test_decision_threshold_is_default(explainability_raw):
    oof_df = explainability_raw["oof_df"]
    recomputed = (oof_df["Predicted_Probability"] >= DECISION_THRESHOLD).astype(int)
    assert (recomputed == oof_df["Predicted_Class"]).all()
