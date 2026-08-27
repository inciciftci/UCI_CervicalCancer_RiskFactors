from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PipelineConfig
from .evaluation import _iter_cv_splits, _make_cv, _score_model
from .model_comparison import (
    bootstrap_paired_ci,
    count_fold_wins,
    effect_size_label,
    rank_biserial_effect_size,
    wilcoxon_paired_test,
)
from .models import get_scorers
from .threshold_tuning import (
    _fit_fold_preprocessor,
    _safe_inner_n_splits,
    get_positive_proba,
    metrics_at_threshold,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_NAME = "LogReg-L2"
UNTUNED_C = 0.01
N_TRIALS_DEFAULT = 50
C_MIN = 1e-4
C_MAX = 1e3
CLASSIFICATION_THRESHOLD = 0.50

COMPARISON_METRICS = (
    "PR_AUC",
    "MCC",
    "Recall",
    "Specificity",
    "Precision",
    "F1",
    "ROC_AUC",
    "Balanced_Accuracy",
)

OUTER_FOLD_COLUMNS = [
    "Repeat",
    "Fold",
    "Fold_ID",
    "Best_C",
    "Best_Inner_PR_AUC",
    "Outer_PR_AUC",
    "Outer_ROC_AUC",
    "Outer_MCC",
    "Outer_Recall",
    "Outer_Specificity",
    "Outer_Precision",
    "Outer_F1",
    "Outer_Balanced_Accuracy",
    "Outer_Accuracy",
    "N_Train",
    "N_Validation",
    "N_Positive_Train",
    "N_Positive_Validation",
]

OOF_COLUMNS = [
    "Original_Row_Index",
    "Repeat",
    "Fold",
    "Fold_ID",
    "True_Label",
    "Predicted_Probability",
    "Predicted_Class",
    "Best_C",
]

TRIAL_COLUMNS = [
    "Fold_ID",
    "Trial_Number",
    "C",
    "Inner_PR_AUC",
    "Trial_State",
]

COMPARISON_COLUMNS = [
    "Metric",
    "Untuned_Mean",
    "Tuned_Mean",
    "Mean_Delta",
    "Untuned_Std",
    "Tuned_Std",
    "Tuned_Wins",
    "Untuned_Wins",
    "Ties",
    "Bootstrap_CI_Lower",
    "Bootstrap_CI_Upper",
    "Wilcoxon_Stat",
    "Wilcoxon_p",
    "Effect_Size",
    "Effect_Size_Label",
]

STABILITY_COLUMNS = [
    "Statistic",
    "Best_C",
]

UNTUNED_BENCHMARK_REFERENCE = {
    "PR_AUC": 0.1840,
    "MCC": 0.1705,
    "Recall": 0.4582,
    "Specificity": 0.8180,
    "Precision": 0.1491,
    "F1": 0.2239,
    "ROC_AUC": 0.6490,
    "Balanced_Accuracy": 0.6381,
    "Accuracy": 0.7949,
}

BENCHMARK_TOLERANCE = 0.002


def optimization_results_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "results" / "optimization"


def optimization_paths() -> dict[str, Path]:
    base = optimization_results_dir()
    return {
        "outer_folds": base / "logreg_l2_optuna_outer_folds.csv",
        "oof": base / "logreg_l2_optuna_oof_predictions.csv",
        "trials": base / "logreg_l2_optuna_trials.csv",
        "stability": base / "logreg_l2_optuna_parameter_stability.csv",
        "comparison": base / "logreg_l2_optuna_comparison.csv",
        "report": base / "logreg_l2_optuna_report.md",
    }


def _fold_repeat_labels(fold_id: int, n_splits: int) -> tuple[int, int]:
    idx = fold_id - 1
    repeat = idx // n_splits + 1
    fold = idx % n_splits + 1
    return repeat, fold


def inner_cv_random_state(config: PipelineConfig, fold_id: int) -> int:
    """Deterministic inner-CV seed per outer fold."""
    return int(config.random_state + fold_id * 1000)


def optuna_sampler_seed(config: PipelineConfig, fold_id: int) -> int:
    return int(config.random_state + fold_id)


def make_logreg_l2(C: float, random_state: int = 42) -> Pipeline:
    """LogReg-L2 with fold-specific C; other settings match model zoo defaults."""
    return Pipeline(
        [
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    C=C,
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def inner_cv_mean_pr_auc(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
    C: float,
    inner_random_state: int,
    model_random_state: int,
    *,
    forbidden_indices: Optional[set[int]] = None,
) -> float:
    """
    Mean inner-fold PR-AUC for a single C on outer-train data only.

    Preprocessing is fit on each inner train fold — never on full outer train.
    """
    train_df = train_df.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    n_inner = _safe_inner_n_splits(y_train, config.inner_cv_n_splits)
    inner_cv = StratifiedKFold(
        n_splits=n_inner,
        shuffle=True,
        random_state=inner_random_state,
    )

    inner_scores: list[float] = []
    for inner_train_idx, inner_val_idx in inner_cv.split(train_df, y_train):
        if forbidden_indices is not None:
            assert forbidden_indices.isdisjoint(set(inner_train_idx)), (
                "Outer validation indices leaked into inner training fold."
            )
            assert forbidden_indices.isdisjoint(set(inner_val_idx)), (
                "Outer validation indices leaked into inner validation fold."
            )

        inner_train_df = train_df.iloc[inner_train_idx]
        inner_val_df = train_df.iloc[inner_val_idx]
        y_inner_train = y_train.iloc[inner_train_idx]
        y_inner_val = y_train.iloc[inner_val_idx]

        X_inner_train, y_inner_train_aligned, X_inner_val, y_inner_val_aligned = (
            _fit_fold_preprocessor(
                config,
                inner_train_df,
                y_inner_train,
                inner_val_df,
                y_inner_val,
            )
        )

        model = make_logreg_l2(C, model_random_state)
        model.fit(X_inner_train, y_inner_train_aligned)
        proba = get_positive_proba(model, X_inner_val)
        inner_scores.append(
            float(average_precision_score(y_inner_val_aligned, proba))
        )

    return float(np.mean(inner_scores))


def create_objective(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
    fold_id: int,
) -> Callable[[optuna.Trial], float]:
    """Optuna objective: maximize mean inner-CV PR-AUC on outer train only."""
    inner_seed = inner_cv_random_state(config, fold_id)

    def objective(trial: optuna.Trial) -> float:
        C = trial.suggest_float("C", C_MIN, C_MAX, log=True)
        return inner_cv_mean_pr_auc(
            train_df,
            y_train,
            config,
            C,
            inner_seed,
            config.random_state,
        )

    return objective


def evaluate_outer_fold(
    config: PipelineConfig,
    train_df: pd.DataFrame,
    y_train: pd.Series,
    test_df: pd.DataFrame,
    y_test: pd.Series,
    C: float,
    random_state: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Fit on full outer train with best C; score outer validation at threshold 0.5."""
    X_train, y_train_aligned, X_test, y_test_aligned = _fit_fold_preprocessor(
        config, train_df, y_train, test_df, y_test
    )
    model = make_logreg_l2(C, random_state)
    model.fit(X_train, y_train_aligned)
    proba = get_positive_proba(model, X_test)

    y_val = y_test_aligned.to_numpy(dtype=int)
    cls_metrics = metrics_at_threshold(y_val, proba, CLASSIFICATION_THRESHOLD)
    metrics = {
        "Outer_PR_AUC": float(average_precision_score(y_val, proba)),
        "Outer_ROC_AUC": float(roc_auc_score(y_val, proba)),
        **{f"Outer_{k}": v for k, v in cls_metrics.items()},
    }
    return metrics, proba


def _untuned_metric_column(metric: str) -> str:
    mapping = {
        "PR_AUC": "LogReg_PR_AUC",
        "MCC": "LogReg_MCC",
        "Recall": "LogReg_Recall",
        "Specificity": "LogReg_Specificity",
        "F1": "LogReg_F1",
        "ROC_AUC": "LogReg_ROC_AUC",
    }
    return mapping.get(metric, "")


def _tuned_metric_column(metric: str) -> str:
    if metric == "PR_AUC":
        return "Outer_PR_AUC"
    if metric == "ROC_AUC":
        return "Outer_ROC_AUC"
    return f"Outer_{metric}"


def load_untuned_fold_records() -> Optional[pd.DataFrame]:
    """Load existing 25-fold untuned LogReg-L2 records from paired comparison CSV."""
    root = Path(__file__).resolve().parents[1] / "results"
    candidate = root / "biopsy_logreg_vs_extratrees_paired_folds.csv"
    if not candidate.exists():
        return None

    df = pd.read_csv(candidate)
    required = {"Fold_ID", "LogReg_PR_AUC", "LogReg_MCC", "LogReg_Recall"}
    if not required.issubset(df.columns):
        return None
    return df.sort_values("Fold_ID").reset_index(drop=True)


def compute_untuned_outer_folds(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
) -> pd.DataFrame:
    """Compute full untuned (C=0.01) outer-fold metrics on shared CV splits."""
    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)
    scorers = get_scorers()

    rows: list[dict] = []
    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        train_df = df_raw.iloc[train_idx]
        test_df = df_raw.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        X_train, y_train_aligned, X_test, y_test_aligned = _fit_fold_preprocessor(
            config, train_df, y_train, test_df, y_test
        )
        model = make_logreg_l2(UNTUNED_C, config.random_state)
        model.fit(X_train, y_train_aligned)
        scorer_scores = _score_model(model, X_test, y_test_aligned, scorers)

        row = {"Fold_ID": fold_id}
        for metric in COMPARISON_METRICS:
            scorer_key = "PR_AUC_AP" if metric == "PR_AUC" else metric
            row[f"Untuned_{metric}"] = scorer_scores[scorer_key]
        rows.append(row)

    return pd.DataFrame(rows)


def merge_untuned_records(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
) -> pd.DataFrame:
    """
    Prefer existing paired-fold LogReg records; supplement missing metrics via recompute.
    """
    paired = load_untuned_fold_records()
    if paired is None:
        return compute_untuned_outer_folds(df_raw, y, config, cv=cv)

    merged = paired[["Fold_ID"]].copy()
    for metric in COMPARISON_METRICS:
        paired_col = _untuned_metric_column(metric)
        if paired_col and paired_col in paired.columns:
            merged[f"Untuned_{metric}"] = paired[paired_col].values

    missing = [m for m in COMPARISON_METRICS if f"Untuned_{m}" not in merged.columns]
    if missing:
        computed = compute_untuned_outer_folds(df_raw, y, config, cv=cv)
        merged = merged.merge(computed[["Fold_ID"] + [f"Untuned_{m}" for m in missing]], on="Fold_ID")
    return merged.sort_values("Fold_ID").reset_index(drop=True)


def aggregate_comparison(
    outer_fold_df: pd.DataFrame,
    untuned_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """Paired untuned vs tuned comparison on identical Fold_IDs."""
    merged = outer_fold_df.merge(untuned_df, on="Fold_ID", how="inner")
    rows: list[dict] = []

    for metric in COMPARISON_METRICS:
        untuned_col = f"Untuned_{metric}"
        tuned_col = _tuned_metric_column(metric)
        untuned_vals = merged[untuned_col].to_numpy(dtype=float)
        tuned_vals = merged[tuned_col].to_numpy(dtype=float)
        deltas = tuned_vals - untuned_vals

        tuned_wins, untuned_wins, ties = count_fold_wins(deltas)
        ci_lower, ci_upper = (
            bootstrap_paired_ci(deltas, random_state=random_state)
            if metric in {"PR_AUC", "MCC", "Recall"}
            else (float("nan"), float("nan"))
        )
        w_stat, w_p = (
            wilcoxon_paired_test(deltas)
            if metric in {"PR_AUC", "MCC", "Recall"}
            else (float("nan"), float("nan"))
        )
        effect = (
            rank_biserial_effect_size(deltas)
            if metric in {"PR_AUC", "MCC", "Recall"}
            else float("nan")
        )

        rows.append(
            {
                "Metric": metric,
                "Untuned_Mean": float(np.mean(untuned_vals)),
                "Tuned_Mean": float(np.mean(tuned_vals)),
                "Mean_Delta": float(np.mean(deltas)),
                "Untuned_Std": float(np.std(untuned_vals)),
                "Tuned_Std": float(np.std(tuned_vals)),
                "Tuned_Wins": tuned_wins,
                "Untuned_Wins": untuned_wins,
                "Ties": ties,
                "Bootstrap_CI_Lower": ci_lower,
                "Bootstrap_CI_Upper": ci_upper,
                "Wilcoxon_Stat": w_stat,
                "Wilcoxon_p": w_p,
                "Effect_Size": effect,
                "Effect_Size_Label": (
                    effect_size_label(effect)
                    if metric in {"PR_AUC", "MCC", "Recall"} and np.isfinite(effect)
                    else ""
                ),
            }
        )

    summary = pd.DataFrame(rows)
    for col in COMPARISON_COLUMNS:
        if col not in summary.columns:
            summary[col] = np.nan
    return summary[COMPARISON_COLUMNS]


def aggregate_parameter_stability(outer_fold_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Best_C distribution across outer folds."""
    c_vals = outer_fold_df["Best_C"].to_numpy(dtype=float)
    log_c = np.log10(c_vals)
    rows = [
        {"Statistic": "mean", "Best_C": float(np.mean(c_vals))},
        {"Statistic": "median", "Best_C": float(np.median(c_vals))},
        {"Statistic": "std", "Best_C": float(np.std(c_vals))},
        {"Statistic": "min", "Best_C": float(np.min(c_vals))},
        {"Statistic": "max", "Best_C": float(np.max(c_vals))},
        {"Statistic": "geometric_mean", "Best_C": float(10 ** np.mean(log_c))},
    ]
    return pd.DataFrame(rows)[STABILITY_COLUMNS]


def check_untuned_benchmark_consistency(
    untuned_df: pd.DataFrame,
    tolerance: float = BENCHMARK_TOLERANCE,
) -> dict:
    details: list[dict] = []
    all_passed = True
    for metric, ref in UNTUNED_BENCHMARK_REFERENCE.items():
        col = f"Untuned_{metric}"
        if col not in untuned_df.columns:
            continue
        computed = float(untuned_df[col].mean())
        deviation = computed - ref
        passed = abs(deviation) <= tolerance
        if not passed:
            all_passed = False
        details.append(
            {
                "Metric": metric,
                "Expected": ref,
                "Computed": computed,
                "Deviation": deviation,
                "Tolerance": tolerance,
                "Passed": passed,
            }
        )
    message = (
        "Untuned benchmark sanity check passed within tolerance."
        if all_passed
        else "Untuned benchmark sanity check FAILED — means differ from reference."
    )
    return {"passed": all_passed, "message": message, "details": details}


def determine_optimization_verdict(comparison_df: pd.DataFrame) -> str:
    """
    Classify outer-CV improvement based on PR-AUC delta and secondary metrics.
    """
    if comparison_df.empty:
        return "NO MEANINGFUL IMPROVEMENT"

    pr_row = comparison_df.loc[comparison_df["Metric"] == "PR_AUC"].iloc[0]
    mcc_row = comparison_df.loc[comparison_df["Metric"] == "MCC"].iloc[0]
    recall_row = comparison_df.loc[comparison_df["Metric"] == "Recall"].iloc[0]

    pr_delta = float(pr_row["Mean_Delta"])
    mcc_delta = float(mcc_row["Mean_Delta"])
    recall_delta = float(recall_row["Mean_Delta"])
    pr_ci_low = float(pr_row["Bootstrap_CI_Lower"])
    pr_wins = int(pr_row["Tuned_Wins"])

    if pr_delta < -0.005:
        return "PERFORMANCE DECREASE"

    if pr_delta >= 0.01 and pr_wins >= 15 and pr_ci_low > 0:
        return "CLEAR IMPROVEMENT"

    if pr_delta >= 0.003 or (pr_delta > 0 and mcc_delta >= 0 and recall_delta >= -0.02):
        return "MODEST IMPROVEMENT"

    if abs(pr_delta) < 0.003 and mcc_delta <= 0 and recall_delta <= 0:
        return "NO MEANINGFUL IMPROVEMENT"

    if pr_delta > 0:
        return "MODEST IMPROVEMENT"

    return "NO MEANINGFUL IMPROVEMENT"


def run_nested_logreg_optuna(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
    n_trials: int = N_TRIALS_DEFAULT,
    *,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    Leakage-safe nested Optuna HPO for LogReg-L2 (Biopsy / Dx Included).

    Outer: RepeatedStratifiedKFold (5×5). Inner: StratifiedKFold (5-fold).
    """
    config = PipelineConfig.from_yaml(
        mode="production",
        exclude_dx_columns=False,
        random_state=config.random_state,
        cv_n_splits=config.cv_n_splits,
        cv_n_repeats=config.cv_n_repeats,
    )
    config.mode = "production"

    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)

    outer_rows: list[dict] = []
    oof_rows: list[dict] = []
    trial_rows: list[dict] = []

    n_total = len(splits)
    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        if progress_callback is not None:
            progress_callback(fold_id, n_total)

        repeat, fold = _fold_repeat_labels(fold_id, config.cv_n_splits)
        train_df = df_raw.iloc[train_idx]
        test_df = df_raw.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        assert set(train_idx).isdisjoint(set(test_idx)), (
            "Outer train/validation overlap detected."
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=optuna_sampler_seed(config, fold_id)),
        )
        objective = create_objective(
            train_df.reset_index(drop=True),
            y_train.reset_index(drop=True),
            config,
            fold_id,
        )

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        for trial in study.trials:
            trial_rows.append(
                {
                    "Fold_ID": fold_id,
                    "Trial_Number": trial.number + 1,
                    "C": trial.params.get("C", np.nan),
                    "Inner_PR_AUC": (
                        float(trial.value) if trial.value is not None else np.nan
                    ),
                    "Trial_State": trial.state.name,
                }
            )

        best_c = float(study.best_params["C"])
        best_inner = float(study.best_value)

        outer_metrics, proba = evaluate_outer_fold(
            config,
            train_df,
            y_train,
            test_df,
            y_test,
            best_c,
            config.random_state,
        )

        outer_rows.append(
            {
                "Repeat": repeat,
                "Fold": fold,
                "Fold_ID": fold_id,
                "Best_C": best_c,
                "Best_Inner_PR_AUC": best_inner,
                "N_Train": len(train_idx),
                "N_Validation": len(test_idx),
                "N_Positive_Train": int(y_train.sum()),
                "N_Positive_Validation": int(y_test.sum()),
                **outer_metrics,
            }
        )

        y_val = y_test.to_numpy(dtype=int)
        pred_class = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
        for i, orig_idx in enumerate(test_idx):
            oof_rows.append(
                {
                    "Original_Row_Index": int(orig_idx),
                    "Repeat": repeat,
                    "Fold": fold,
                    "Fold_ID": fold_id,
                    "True_Label": int(y_val[i]),
                    "Predicted_Probability": float(proba[i]),
                    "Predicted_Class": int(pred_class[i]),
                    "Best_C": best_c,
                }
            )

    outer_fold_df = pd.DataFrame(outer_rows)
    for col in OUTER_FOLD_COLUMNS:
        if col not in outer_fold_df.columns:
            outer_fold_df[col] = np.nan
    outer_fold_df = outer_fold_df[OUTER_FOLD_COLUMNS]

    oof_df = pd.DataFrame(oof_rows)[OOF_COLUMNS]
    trials_df = pd.DataFrame(trial_rows)[TRIAL_COLUMNS]

    untuned_df = merge_untuned_records(df_raw, y, config, cv=cv_obj)
    comparison_df = aggregate_comparison(
        outer_fold_df, untuned_df, random_state=config.random_state
    )
    stability_df = aggregate_parameter_stability(outer_fold_df)
    sanity = check_untuned_benchmark_consistency(untuned_df)
    verdict = determine_optimization_verdict(comparison_df)

    return {
        "outer_folds": outer_fold_df,
        "oof": oof_df,
        "trials": trials_df,
        "stability": stability_df,
        "comparison": comparison_df,
        "untuned_folds": untuned_df,
        "sanity": sanity,
        "verdict": verdict,
        "config": config,
        "n_trials": n_trials,
    }
