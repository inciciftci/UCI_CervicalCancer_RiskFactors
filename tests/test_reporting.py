from __future__ import annotations

import pandas as pd
import pytest

from src.reporting import (
    build_comparison_export,
    prepare_results_csv,
    result_paths,
    write_markdown_report,
)


@pytest.fixture
def sample_results():
    return pd.DataFrame([
        {
            "Model": "LogReg-L2",
            "Dx_Mode": "included",
            "PR_AUC_Mean": 0.184,
            "PR_AUC_Std": 0.01,
            "MCC_Mean": 0.1705,
            "MCC_Std": 0.02,
            "Recall_Mean": 0.4582,
            "Recall_Std": 0.03,
            "Specificity_Mean": 0.818,
            "Specificity_Std": 0.02,
            "Precision_Mean": 0.15,
            "F1_Mean": 0.2239,
            "ROC_AUC_Mean": 0.65,
            "Balanced_Accuracy_Mean": 0.63,
            "Accuracy_Mean": 0.78,
            "Imbalance_Handling": "class_weight=balanced",
        },
        {
            "Model": "Baseline",
            "Dx_Mode": "included",
            "PR_AUC_Mean": 0.0717,
            "PR_AUC_Std": 0.005,
            "MCC_Mean": 0.0168,
            "MCC_Std": 0.01,
            "Recall_Mean": 0.08,
            "Recall_Std": 0.01,
            "Specificity_Mean": 0.9368,
            "Specificity_Std": 0.01,
            "Precision_Mean": 0.08,
            "F1_Mean": 0.08,
            "ROC_AUC_Mean": 0.5,
            "Balanced_Accuracy_Mean": 0.5,
            "Accuracy_Mean": 0.9,
            "Imbalance_Handling": "no native cost-sensitive weighting",
        },
    ])


def test_prepare_results_csv_rank_and_sort(sample_results):
    out = prepare_results_csv(sample_results)
    assert list(out.columns) == [
        "Rank",
        "Model",
        "PR_AUC_Mean",
        "PR_AUC_Std",
        "MCC_Mean",
        "MCC_Std",
        "Recall_Mean",
        "Recall_Std",
        "Specificity_Mean",
        "Specificity_Std",
        "Precision_Mean",
        "F1_Mean",
        "ROC_AUC_Mean",
        "Balanced_Accuracy_Mean",
        "Accuracy_Mean",
        "Imbalance_Handling",
    ]
    assert out.iloc[0]["Model"] == "LogReg-L2"
    assert out.iloc[0]["Rank"] == 1


def test_build_comparison_export_delta(sample_results):
    excluded = sample_results.copy()
    excluded["PR_AUC_Mean"] = excluded["PR_AUC_Mean"] - 0.04
    excluded["MCC_Mean"] = excluded["MCC_Mean"] - 0.07
    excluded["Dx_Mode"] = "excluded"

    comp = build_comparison_export(sample_results, excluded)
    row = comp.loc[comp["Model"] == "LogReg-L2"].iloc[0]
    assert row["Delta_PR_AUC"] == pytest.approx(0.04, abs=1e-6)
    assert row["Delta_MCC"] == pytest.approx(0.07, abs=1e-6)


def test_fast_result_paths():
    paths = result_paths(fast=True)
    assert "fast" in paths["included"].name
    assert "fast" in paths["excluded"].name


def test_write_markdown_report(tmp_path, sample_results):
    paths = {
        "included": tmp_path / "included.csv",
        "excluded": tmp_path / "excluded.csv",
        "comparison": tmp_path / "comparison.csv",
        "report": tmp_path / "report.md",
    }
    report = write_markdown_report(
        included=sample_results,
        config=None,
        paths=paths,
    )
    text = report.read_text(encoding="utf-8")
    assert "Primary Benchmark — Dx Included" in text
    assert "Best PR-AUC: LogReg-L2" in text
    assert "Baseline PR-AUC" in text
