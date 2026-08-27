from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import PipelineConfig
from .evaluation import _iter_cv_splits, _make_cv
from .models import clone_model_for_fold, get_model_zoo
from .preprocessor import CervicalPreprocessor, validate_feature_matrix

FINALIST_MODELS = ("ExtraTrees", "LogReg-L2", "Stacking")

THRESHOLD_STRATEGIES = ("recall60_mcc", "max_mcc", "max_f1")

FOLD_RESULT_COLUMNS = [
    "Model",
    "Outer_Fold",
    "Selected_Threshold",
    "Threshold_Strategy",
    "Recall_Constraint_Met",
    "PR_AUC",
    "ROC_AUC",
    "MCC_Default_050",
    "Recall_Default_050",
    "Specificity_Default_050",
    "Precision_Default_050",
    "F1_Default_050",
    "MCC_Tuned",
    "Recall_Tuned",
    "Specificity_Tuned",
    "Precision_Tuned",
    "F1_Tuned",
    "Balanced_Accuracy_Tuned",
    "Accuracy_Tuned",
]

SUMMARY_COLUMNS = [
    "Model",
    "Threshold_Mean",
    "Threshold_Std",
    "Threshold_Median",
    "Threshold_Min",
    "Threshold_Max",
    "Threshold_Instability_Flag",
    "PR_AUC_Mean",
    "PR_AUC_Std",
    "MCC_0.5_Mean",
    "MCC_Tuned_Mean",
    "Delta_MCC",
    "Recall_0.5_Mean",
    "Recall_Tuned_Mean",
    "Delta_Recall",
    "Specificity_0.5_Mean",
    "Specificity_Tuned_Mean",
    "Delta_Specificity",
    "Precision_0.5_Mean",
    "Precision_Tuned_Mean",
    "Delta_Precision",
    "F1_0.5_Mean",
    "F1_Tuned_Mean",
    "Delta_F1",
    "Recall_Constraint_Success_Rate",
]

# Std above this value flags high threshold instability (heuristic).
THRESHOLD_INSTABILITY_STD = 0.25


def get_positive_proba(model, X) -> np.ndarray:
    """Extract positive-class probability consistent with benchmark scoring."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        scores = proba[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        raise TypeError(f"Model {type(model).__name__} has no probability interface.")
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite values in predicted probabilities/scores.")
    return scores


def threshold_grid(config: PipelineConfig) -> np.ndarray:
    grid = np.arange(
        config.threshold_min,
        config.threshold_max + config.threshold_step / 2,
        config.threshold_step,
    )
    return np.round(grid, 10)


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    denom = tn + fp
    return float(tn / denom) if denom > 0 else 0.0


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Specificity": _specificity(y_true, y_pred),
        "Precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
    }


def metrics_at_threshold(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    return classification_metrics(y_true, y_pred)


def _evaluate_threshold_on_oof(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    return metrics_at_threshold(y_true, proba, threshold)


def _tiebreak_key(
    mcc: float,
    recall: float,
    specificity: float,
    threshold: float,
) -> tuple:
    return (
        mcc,
        recall,
        specificity,
        -abs(threshold - 0.5),
    )


def select_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    grid: np.ndarray,
    strategy: str = "recall60_mcc",
    recall_min: float = 0.60,
) -> tuple[float, bool]:
    """
    Select threshold from OOF predictions only.

    Returns (selected_threshold, recall_constraint_met).
    """
    if strategy not in THRESHOLD_STRATEGIES:
        raise ValueError(
            f"Unknown threshold strategy '{strategy}'; "
            f"expected one of {THRESHOLD_STRATEGIES}."
        )

    candidates: list[tuple[float, dict[str, float]]] = []
    for t in grid:
        metrics = _evaluate_threshold_on_oof(y_true, proba, float(t))
        candidates.append((float(t), metrics))

    recall_constraint_met = True
    if strategy == "recall60_mcc":
        filtered = [c for c in candidates if c[1]["Recall"] >= recall_min]
        if not filtered:
            recall_constraint_met = False
            pool = candidates
        else:
            pool = filtered
        best = max(
            pool,
            key=lambda c: _tiebreak_key(
                c[1]["MCC"], c[1]["Recall"], c[1]["Specificity"], c[0]
            ),
        )
    elif strategy == "max_mcc":
        best = max(
            candidates,
            key=lambda c: _tiebreak_key(
                c[1]["MCC"], c[1]["Recall"], c[1]["Specificity"], c[0]
            ),
        )
    else:  # max_f1
        best = max(
            candidates,
            key=lambda c: (
                c[1]["F1"],
                c[1]["MCC"],
                c[1]["Recall"],
                -abs(c[0] - 0.5),
            ),
        )

    return best[0], recall_constraint_met


def _safe_inner_n_splits(y_train: pd.Series, requested: int) -> int:
    """Limit inner splits so each fold retains both classes."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    max_splits = min(requested, n_pos, n_neg)
    return max(2, max_splits)


def _fit_fold_preprocessor(
    config: PipelineConfig,
    train_df: pd.DataFrame,
    y_train: pd.Series,
    test_df: pd.DataFrame,
    y_test: pd.Series,
):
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
    return X_train, y_train_aligned, X_test, y_test_aligned


def generate_oof_probabilities(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    model_name: str,
    outer_train_idx: np.ndarray,
    models: dict,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inner CV OOF probabilities on outer training indices only.

    Each inner fold fits preprocessor + model on inner train only.
    """
    train_df = df_raw.iloc[outer_train_idx]
    y_train = y.iloc[outer_train_idx].reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)

    n_inner = _safe_inner_n_splits(y_train, config.inner_cv_n_splits)
    inner_cv = StratifiedKFold(
        n_splits=n_inner,
        shuffle=True,
        random_state=random_state,
    )

    oof_proba = np.full(len(y_train), np.nan)
    for inner_train_idx, inner_val_idx in inner_cv.split(train_df, y_train):
        inner_train_df = train_df.iloc[inner_train_idx]
        inner_val_df = train_df.iloc[inner_val_idx]
        y_inner_train = y_train.iloc[inner_train_idx]
        y_inner_val = y_train.iloc[inner_val_idx]

        X_inner_train, y_inner_train_aligned, X_inner_val, _ = _fit_fold_preprocessor(
            config,
            inner_train_df,
            y_inner_train,
            inner_val_df,
            y_inner_val,
        )

        model = clone_model_for_fold(
            model_name, models[model_name], y_inner_train_aligned, random_state
        )
        model.fit(X_inner_train, y_inner_train_aligned)
        oof_proba[inner_val_idx] = get_positive_proba(model, X_inner_val)

    if np.isnan(oof_proba).any():
        raise RuntimeError(
            f"OOF probabilities incomplete for {model_name}; "
            "some outer-train samples were never in an inner validation fold."
        )
    return oof_proba, y_train.to_numpy(dtype=int)


def _fit_outer_model_and_predict(
    config: PipelineConfig,
    train_df: pd.DataFrame,
    y_train: pd.Series,
    test_df: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    models: dict,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    X_train, y_train_aligned, X_test, y_test_aligned = _fit_fold_preprocessor(
        config, train_df, y_train, test_df, y_test
    )
    model = clone_model_for_fold(
        model_name, models[model_name], y_train_aligned, random_state
    )
    model.fit(X_train, y_train_aligned)
    proba = get_positive_proba(model, X_test)
    return proba, y_test_aligned.to_numpy(dtype=int)


def tune_threshold_for_finalists(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    model_names: Optional[list[str]] = None,
    cv=None,
    strategy: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leakage-safe threshold tuning for finalist models (Dx Included only).

    Outer train → inner OOF → threshold selection → outer validation evaluation.
    """
    strategy = strategy or config.threshold_strategy
    if strategy not in THRESHOLD_STRATEGIES:
        raise ValueError(f"Invalid threshold strategy: {strategy}")

    names = list(model_names or FINALIST_MODELS)
    for name in names:
        if name not in FINALIST_MODELS:
            raise ValueError(
                f"Model '{name}' is not a finalist; allowed: {FINALIST_MODELS}"
            )

    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    models = get_model_zoo(float(neg_pos), config.random_state, model_names=names)
    grid = threshold_grid(config)
    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)

    rows: list[dict] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
        train_df = df_raw.iloc[train_idx]
        test_df = df_raw.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        for name in names:
            if name not in models:
                continue
            try:
                oof_proba, y_oof = generate_oof_probabilities(
                    df_raw,
                    y,
                    config,
                    name,
                    np.asarray(train_idx),
                    models,
                    config.random_state,
                )
                selected_t, recall_met = select_threshold(
                    y_oof,
                    oof_proba,
                    grid,
                    strategy=strategy,
                    recall_min=config.threshold_recall_min,
                )

                val_proba, y_val = _fit_outer_model_and_predict(
                    config,
                    train_df,
                    y_train,
                    test_df,
                    y_test,
                    name,
                    models,
                    config.random_state,
                )

                default_metrics = metrics_at_threshold(y_val, val_proba, 0.5)
                tuned_metrics = metrics_at_threshold(y_val, val_proba, selected_t)

                pr_auc = float(average_precision_score(y_val, val_proba))
                roc_auc = float(roc_auc_score(y_val, val_proba))

                rows.append({
                    "Model": name,
                    "Outer_Fold": fold_idx,
                    "Selected_Threshold": selected_t,
                    "Threshold_Strategy": strategy,
                    "Recall_Constraint_Met": recall_met,
                    "PR_AUC": pr_auc,
                    "ROC_AUC": roc_auc,
                    "MCC_Default_050": default_metrics["MCC"],
                    "Recall_Default_050": default_metrics["Recall"],
                    "Specificity_Default_050": default_metrics["Specificity"],
                    "Precision_Default_050": default_metrics["Precision"],
                    "F1_Default_050": default_metrics["F1"],
                    "MCC_Tuned": tuned_metrics["MCC"],
                    "Recall_Tuned": tuned_metrics["Recall"],
                    "Specificity_Tuned": tuned_metrics["Specificity"],
                    "Precision_Tuned": tuned_metrics["Precision"],
                    "F1_Tuned": tuned_metrics["F1"],
                    "Balanced_Accuracy_Tuned": tuned_metrics["Balanced_Accuracy"],
                    "Accuracy_Tuned": tuned_metrics["Accuracy"],
                })
            except Exception as exc:
                print(
                    f"  {name} fold {fold_idx} threshold tuning failed: "
                    f"{type(exc).__name__}: {exc}"
                )

    fold_df = pd.DataFrame(rows)
    if fold_df.empty:
        return (
            pd.DataFrame(columns=FOLD_RESULT_COLUMNS),
            pd.DataFrame(columns=SUMMARY_COLUMNS),
        )

    for col in FOLD_RESULT_COLUMNS:
        if col not in fold_df.columns:
            fold_df[col] = np.nan
    fold_df = fold_df[FOLD_RESULT_COLUMNS]

    summary_df = aggregate_threshold_summary(fold_df)
    return fold_df, summary_df


def aggregate_threshold_summary(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold threshold tuning results across 25 outer folds."""
    if fold_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    summary_rows: list[dict] = []
    for model, group in fold_df.groupby("Model"):
        thresh_std = float(group["Selected_Threshold"].std())
        instability = (
            "high threshold instability"
            if thresh_std >= THRESHOLD_INSTABILITY_STD
            else ""
        )
        row = {
            "Model": model,
            "Threshold_Mean": float(group["Selected_Threshold"].mean()),
            "Threshold_Std": thresh_std,
            "Threshold_Median": float(group["Selected_Threshold"].median()),
            "Threshold_Min": float(group["Selected_Threshold"].min()),
            "Threshold_Max": float(group["Selected_Threshold"].max()),
            "Threshold_Instability_Flag": instability,
            "PR_AUC_Mean": float(group["PR_AUC"].mean()),
            "PR_AUC_Std": float(group["PR_AUC"].std()),
            "MCC_0.5_Mean": float(group["MCC_Default_050"].mean()),
            "MCC_Tuned_Mean": float(group["MCC_Tuned"].mean()),
            "Delta_MCC": float(group["MCC_Tuned"].mean() - group["MCC_Default_050"].mean()),
            "Recall_0.5_Mean": float(group["Recall_Default_050"].mean()),
            "Recall_Tuned_Mean": float(group["Recall_Tuned"].mean()),
            "Delta_Recall": float(
                group["Recall_Tuned"].mean() - group["Recall_Default_050"].mean()
            ),
            "Specificity_0.5_Mean": float(group["Specificity_Default_050"].mean()),
            "Specificity_Tuned_Mean": float(group["Specificity_Tuned"].mean()),
            "Delta_Specificity": float(
                group["Specificity_Tuned"].mean()
                - group["Specificity_Default_050"].mean()
            ),
            "Precision_0.5_Mean": float(group["Precision_Default_050"].mean()),
            "Precision_Tuned_Mean": float(group["Precision_Tuned"].mean()),
            "Delta_Precision": float(
                group["Precision_Tuned"].mean() - group["Precision_Default_050"].mean()
            ),
            "F1_0.5_Mean": float(group["F1_Default_050"].mean()),
            "F1_Tuned_Mean": float(group["F1_Tuned"].mean()),
            "Delta_F1": float(group["F1_Tuned"].mean() - group["F1_Default_050"].mean()),
            "Recall_Constraint_Success_Rate": float(
                group["Recall_Constraint_Met"].mean()
            ),
        }
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    for col in SUMMARY_COLUMNS:
        if col not in summary.columns:
            summary[col] = np.nan
    return summary[SUMMARY_COLUMNS]
