from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import PipelineConfig
from .models import (
    NO_NATIVE_IMBALANCE_HANDLING,
    clone_model_for_fold,
    get_model_zoo,
    get_scorers,
)
from .preprocessor import CervicalPreprocessor, validate_feature_matrix


RESULT_COLUMNS = [
    "Model",
    "Dx_Mode",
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


def _format_results(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    table = pd.DataFrame(rows)
    for col in RESULT_COLUMNS:
        if col not in table.columns:
            table[col] = np.nan
    return table[RESULT_COLUMNS].sort_values(
        ["PR_AUC_Mean", "MCC_Mean", "Recall_Mean"],
        ascending=False,
    ).reset_index(drop=True)


def _imbalance_label(model_name: str) -> str:
    if model_name in NO_NATIVE_IMBALANCE_HANDLING:
        return "no native cost-sensitive weighting"
    if model_name in {"RandomForest", "ExtraTrees"}:
        return "class_weight=balanced_subsample"
    if model_name in {"LogReg-L2", "LogReg-L1", "ElasticNet", "SVM-RBF", "Stacking"}:
        return "class_weight=balanced"
    if model_name in {"XGBoost", "LightGBM"}:
        return "scale_pos_weight (fold-specific)"
    return "model-specific cost-sensitive imbalance handling"


def _score_model(model, X_test, y_test, scorers: dict) -> dict[str, float]:
    """
    Classification metrics at threshold=0.5.
    PR-AUC and ROC-AUC use predicted probabilities / decision scores.
    """
    scores = {}
    for metric_name, scorer in scorers.items():
        score_fn = get_scorer(scorer) if isinstance(scorer, str) else scorer
        scores[metric_name] = float(score_fn(model, X_test, y_test))
    return scores


def _iter_cv_splits(df_raw, y, cv):
    if isinstance(cv, list):
        return cv
    return list(cv.split(df_raw, y))


def _make_cv(config: PipelineConfig, cv=None):
    if cv is not None:
        return cv
    return RepeatedStratifiedKFold(
        n_splits=config.cv_n_splits,
        n_repeats=config.cv_n_repeats,
        random_state=config.random_state,
    )


def compare_models_parity(
    X: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    model_names: Optional[Iterable[str]] = None,
    cv=None,
    dx_mode: str = "included",
) -> pd.DataFrame:
    """
    Legacy parity benchmark: preprocessed X with global fit.

    NOT for primary performance reporting — use production mode instead.
    """
    from sklearn.model_selection import cross_validate

    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    models = get_model_zoo(float(neg_pos), config.random_state)
    scorers = get_scorers()
    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(X, y, cv_obj)

    names = list(model_names or models.keys())
    rows = []
    for name in names:
        if name not in models:
            continue
        try:
            result = cross_validate(
                models[name],
                X,
                y,
                cv=splits,
                scoring=scorers,
                n_jobs=-1,
                error_score=np.nan,
            )
            rows.append({
                "Model": name,
                "Dx_Mode": dx_mode,
                "PR_AUC_Mean": float(np.nanmean(result["test_PR_AUC_AP"])),
                "PR_AUC_Std": float(np.nanstd(result["test_PR_AUC_AP"])),
                "MCC_Mean": float(np.nanmean(result["test_MCC"])),
                "MCC_Std": float(np.nanstd(result["test_MCC"])),
                "Recall_Mean": float(np.nanmean(result["test_Recall"])),
                "Recall_Std": float(np.nanstd(result["test_Recall"])),
                "Specificity_Mean": float(np.nanmean(result["test_Specificity"])),
                "Specificity_Std": float(np.nanstd(result["test_Specificity"])),
                "Precision_Mean": float(np.nanmean(result["test_Precision"])),
                "F1_Mean": float(np.nanmean(result["test_F1"])),
                "ROC_AUC_Mean": float(np.nanmean(result["test_ROC_AUC"])),
                "Balanced_Accuracy_Mean": float(np.nanmean(result["test_Balanced_Accuracy"])),
                "Accuracy_Mean": float(np.nanmean(result["test_Accuracy"])),
                "Imbalance_Handling": _imbalance_label(name),
            })
        except Exception as exc:
            print(f"  {name} failed: {type(exc).__name__}: {exc}")

    return _format_results(rows)


def compare_models_production(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    model_names: Optional[Iterable[str]] = None,
    cv=None,
    dx_mode: str = "included",
) -> pd.DataFrame:
    """
    Production benchmark: fold-safe preprocessing + model-specific imbalance handling.

    Each of 25 validation folds evaluates models with threshold=0.5 for
    MCC, Recall, Specificity, F1, Balanced Accuracy, Accuracy.
    """
    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    models = get_model_zoo(float(neg_pos), config.random_state)
    scorers = get_scorers()
    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)

    names = list(model_names or models.keys())
    fold_scores = {name: {m: [] for m in scorers} for name in names}

    for train_idx, test_idx in splits:
        train_df = df_raw.iloc[train_idx]
        test_df = df_raw.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        prep = CervicalPreprocessor(config)
        prep.fit(train_df, y_train)
        featured_train = prep.transform_dataframe(train_df)
        featured_test = prep.transform_dataframe(test_df)

        X_train, y_train_aligned, _ = prep.prepare_xy(
            featured_train, y_train, fit_variance=True
        )
        X_test, y_test_aligned, _ = prep.prepare_xy(
            featured_test, y_test, fitted_columns=prep.feature_columns_
        )
        validate_feature_matrix(
            X_train, X_test, leakage_columns=config.leakage_columns
        )

        for name in names:
            if name not in models:
                continue
            try:
                model = clone_model_for_fold(
                    name, models[name], y_train_aligned, config.random_state
                )
                model.fit(X_train, y_train_aligned)
                fold_result = _score_model(model, X_test, y_test_aligned, scorers)
                for metric_name, value in fold_result.items():
                    fold_scores[name][metric_name].append(value)
            except Exception as exc:
                print(f"  {name} fold failed: {type(exc).__name__}: {exc}")

    rows = []
    for name in names:
        if not fold_scores[name]["PR_AUC_AP"]:
            continue
        rows.append({
            "Model": name,
            "Dx_Mode": dx_mode,
            "PR_AUC_Mean": float(np.mean(fold_scores[name]["PR_AUC_AP"])),
            "PR_AUC_Std": float(np.std(fold_scores[name]["PR_AUC_AP"])),
            "MCC_Mean": float(np.mean(fold_scores[name]["MCC"])),
            "MCC_Std": float(np.std(fold_scores[name]["MCC"])),
            "Recall_Mean": float(np.mean(fold_scores[name]["Recall"])),
            "Recall_Std": float(np.std(fold_scores[name]["Recall"])),
            "Specificity_Mean": float(np.mean(fold_scores[name]["Specificity"])),
            "Specificity_Std": float(np.std(fold_scores[name]["Specificity"])),
            "Precision_Mean": float(np.mean(fold_scores[name]["Precision"])),
            "F1_Mean": float(np.mean(fold_scores[name]["F1"])),
            "ROC_AUC_Mean": float(np.mean(fold_scores[name]["ROC_AUC"])),
            "Balanced_Accuracy_Mean": float(np.mean(fold_scores[name]["Balanced_Accuracy"])),
            "Accuracy_Mean": float(np.mean(fold_scores[name]["Accuracy"])),
            "Imbalance_Handling": _imbalance_label(name),
        })

    return _format_results(rows)


def run_dx_ablation(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    model_names: Optional[Iterable[str]] = None,
    cv=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run Experiment A (Dx Included) and Experiment B (Dx Excluded)
    with identical CV splits and model configs.
    """
    cv = _make_cv(config, cv)
    splits = list(cv.split(df_raw, y))

    cfg_included = PipelineConfig.from_yaml(
        mode=config.mode,
        exclude_dx_columns=False,
        random_state=config.random_state,
        cv_n_splits=config.cv_n_splits,
        cv_n_repeats=config.cv_n_repeats,
    )
    cfg_excluded = PipelineConfig.from_yaml(
        mode=config.mode,
        exclude_dx_columns=True,
        random_state=config.random_state,
        cv_n_splits=config.cv_n_splits,
        cv_n_repeats=config.cv_n_repeats,
    )

    included = compare_models_production(
        df_raw, y, cfg_included, model_names=model_names, cv=splits, dx_mode="included"
    )
    excluded = compare_models_production(
        df_raw, y, cfg_excluded, model_names=model_names, cv=splits, dx_mode="excluded"
    )

    comparison = _dx_ablation_comparison(included, excluded)
    combined = pd.concat([included, excluded], ignore_index=True)
    combined = combined.sort_values(
        ["Dx_Mode", "PR_AUC_Mean"], ascending=[True, False]
    ).reset_index(drop=True)
    return combined, comparison


def _dx_ablation_comparison(included: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    merge = included.merge(
        excluded,
        on="Model",
        suffixes=("_included", "_excluded"),
    )
    merge["delta_PR_AUC"] = (
        merge["PR_AUC_Mean_included"] - merge["PR_AUC_Mean_excluded"]
    )
    merge["delta_MCC"] = merge["MCC_Mean_included"] - merge["MCC_Mean_excluded"]
    cols = [
        "Model",
        "PR_AUC_Mean_included",
        "PR_AUC_Mean_excluded",
        "delta_PR_AUC",
        "MCC_Mean_included",
        "MCC_Mean_excluded",
        "delta_MCC",
        "Recall_Mean_included",
        "Recall_Mean_excluded",
        "Specificity_Mean_included",
        "Specificity_Mean_excluded",
        "F1_Mean_included",
        "F1_Mean_excluded",
        "ROC_AUC_Mean_included",
        "ROC_AUC_Mean_excluded",
        "Balanced_Accuracy_Mean_included",
        "Balanced_Accuracy_Mean_excluded",
    ]
    for col in cols:
        if col not in merge.columns:
            merge[col] = np.nan
    return merge[cols].sort_values("delta_PR_AUC", ascending=False).reset_index(drop=True)


