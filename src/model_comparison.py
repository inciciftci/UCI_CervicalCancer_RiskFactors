from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .config import PipelineConfig
from .evaluation import _iter_cv_splits, _make_cv, _score_model
from .models import clone_model_for_fold, get_model_zoo, get_scorers
from .preprocessor import CervicalPreprocessor, validate_feature_matrix

PAIRED_MODEL_A = "LogReg-L2"
PAIRED_MODEL_B = "ExtraTrees"
PAIRED_MODELS = (PAIRED_MODEL_A, PAIRED_MODEL_B)

SCORER_TO_OUTPUT = {
    "PR_AUC_AP": "PR_AUC",
    "MCC": "MCC",
    "Recall": "Recall",
    "Specificity": "Specificity",
    "F1": "F1",
    "ROC_AUC": "ROC_AUC",
}

PAIRED_METRICS = tuple(SCORER_TO_OUTPUT.values())

FOLD_RESULT_COLUMNS = [
    "Repeat",
    "Fold",
    "Fold_ID",
    "LogReg_PR_AUC",
    "ExtraTrees_PR_AUC",
    "Delta_PR_AUC",
    "LogReg_MCC",
    "ExtraTrees_MCC",
    "Delta_MCC",
    "LogReg_Recall",
    "ExtraTrees_Recall",
    "Delta_Recall",
    "LogReg_Specificity",
    "ExtraTrees_Specificity",
    "Delta_Specificity",
    "LogReg_F1",
    "ExtraTrees_F1",
    "Delta_F1",
    "LogReg_ROC_AUC",
    "ExtraTrees_ROC_AUC",
    "Delta_ROC_AUC",
]

SUMMARY_COLUMNS = [
    "Metric",
    "LogReg_Mean",
    "ExtraTrees_Mean",
    "Mean_Delta",
    "Median_Delta",
    "Std_Delta",
    "Min_Delta",
    "Max_Delta",
    "LogReg_Wins",
    "ExtraTrees_Wins",
    "Ties",
    "Bootstrap_CI_Lower",
    "Bootstrap_CI_Upper",
    "Wilcoxon_Stat",
    "Wilcoxon_p",
    "Effect_Size",
    "Effect_Size_Label",
]

BENCHMARK_SANITY_CHECK = {
    PAIRED_MODEL_A: {
        "PR_AUC": 0.1840,
        "MCC": 0.1705,
        "Recall": 0.4582,
        "Specificity": 0.8180,
        "F1": 0.2239,
    },
    PAIRED_MODEL_B: {
        "PR_AUC": 0.1835,
        "MCC": 0.1778,
        "Recall": 0.3673,
        "Specificity": 0.8802,
        "F1": 0.2352,
    },
}

BENCHMARK_TOLERANCE = 0.002
N_BOOTSTRAP = 10_000
CI_ALPHA = 0.05

EFFECT_SIZE_THRESHOLDS = (
    (0.5, "large"),
    (0.3, "moderate"),
    (0.1, "small"),
)


def _fold_repeat_labels(fold_id: int, n_splits: int) -> tuple[int, int]:
    """Map 1-based Fold_ID to (Repeat, Fold) for RepeatedStratifiedKFold."""
    idx = fold_id - 1
    repeat = idx // n_splits + 1
    fold = idx % n_splits + 1
    return repeat, fold


def _metric_prefix(model_name: str) -> str:
    return "LogReg" if model_name == PAIRED_MODEL_A else "ExtraTrees"


def _delta_column(metric: str) -> str:
    return f"Delta_{metric}"


def _model_column(model_prefix: str, metric: str) -> str:
    return f"{model_prefix}_{metric}"


def rank_biserial_effect_size(differences: np.ndarray) -> float:
    """
    Rank-biserial correlation for paired fold differences (Wilcoxon-compatible).

    Uses non-zero differences only, consistent with scipy.stats.wilcoxon.
    """
    diffs = np.asarray(differences, dtype=float)
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return 0.0
    abs_ranks = stats.rankdata(np.abs(nonzero))
    w_plus = abs_ranks[nonzero > 0].sum()
    w_minus = abs_ranks[nonzero < 0].sum()
    denom = w_plus + w_minus
    if denom == 0:
        return 0.0
    return float((w_plus - w_minus) / denom)


def effect_size_label(effect_size: float) -> str:
    magnitude = abs(float(effect_size))
    for threshold, label in EFFECT_SIZE_THRESHOLDS:
        if magnitude >= threshold:
            return label
    return "negligible"


def bootstrap_paired_ci(
    differences: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = 42,
    alpha: float = CI_ALPHA,
) -> tuple[float, float]:
    """
    Non-parametric bootstrap CI for mean paired difference.

    Resamples paired fold differences jointly (not models independently).
    """
    diffs = np.asarray(differences, dtype=float)
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(random_state)
    boot_means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = diffs[rng.integers(0, n, size=n)]
        boot_means[i] = sample.mean()

    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lower, upper


def wilcoxon_paired_test(differences: np.ndarray) -> tuple[float, float]:
    """
    Two-sided Wilcoxon signed-rank test on paired fold differences.

    H0: median paired difference = 0.
    Uses zero_method='wilcox' for zero-difference handling.
    """
    diffs = np.asarray(differences, dtype=float)
    if len(diffs) == 0:
        return float("nan"), float("nan")
    if np.all(diffs == 0):
        return 0.0, 1.0

    try:
        result = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        return float(result.statistic), float(result.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def count_fold_wins(differences: np.ndarray) -> tuple[int, int, int]:
    """Count LogReg wins (delta>0), ExtraTrees wins (delta<0), ties (delta==0)."""
    diffs = np.asarray(differences, dtype=float)
    logreg_wins = int(np.sum(diffs > 0))
    extratrees_wins = int(np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    return logreg_wins, extratrees_wins, ties


def run_paired_finalist_comparison(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Paired outer-CV comparison: LogReg-L2 vs ExtraTrees on identical folds.

    Uses production fold-safe preprocessing and threshold=0.50 benchmark metrics.
    """
    config = PipelineConfig.from_yaml(
        mode=config.mode,
        exclude_dx_columns=False,
        random_state=config.random_state,
        cv_n_splits=config.cv_n_splits,
        cv_n_repeats=config.cv_n_repeats,
    )
    config.mode = "production"

    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    models = get_model_zoo(
        float(neg_pos), config.random_state, model_names=list(PAIRED_MODELS)
    )
    scorers = get_scorers()
    cv_obj = _make_cv(config, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)

    fold_rows: list[dict] = []
    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        repeat, fold = _fold_repeat_labels(fold_id, config.cv_n_splits)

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

        fold_scores: dict[str, dict[str, float]] = {}
        for name in PAIRED_MODELS:
            model = clone_model_for_fold(
                name, models[name], y_train_aligned, config.random_state
            )
            model.fit(X_train, y_train_aligned)
            scorer_scores = _score_model(model, X_test, y_test_aligned, scorers)
            fold_scores[name] = {
                SCORER_TO_OUTPUT[k]: v
                for k, v in scorer_scores.items()
                if k in SCORER_TO_OUTPUT
            }

        row: dict = {"Repeat": repeat, "Fold": fold, "Fold_ID": fold_id}
        for metric in PAIRED_METRICS:
            lr_val = fold_scores[PAIRED_MODEL_A][metric]
            et_val = fold_scores[PAIRED_MODEL_B][metric]
            row[_model_column("LogReg", metric)] = lr_val
            row[_model_column("ExtraTrees", metric)] = et_val
            row[_delta_column(metric)] = lr_val - et_val
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    for col in FOLD_RESULT_COLUMNS:
        if col not in fold_df.columns:
            fold_df[col] = np.nan
    fold_df = fold_df[FOLD_RESULT_COLUMNS]

    summary_df = aggregate_paired_summary(fold_df, random_state=config.random_state)
    sanity = check_benchmark_consistency(fold_df)

    return fold_df, summary_df, sanity


def aggregate_paired_summary(
    fold_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """Descriptive paired stats + bootstrap CI + Wilcoxon + effect size per metric."""
    if fold_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    rows: list[dict] = []
    for metric in PAIRED_METRICS:
        lr_col = _model_column("LogReg", metric)
        et_col = _model_column("ExtraTrees", metric)
        delta_col = _delta_column(metric)

        lr_vals = fold_df[lr_col].to_numpy(dtype=float)
        et_vals = fold_df[et_col].to_numpy(dtype=float)
        deltas = fold_df[delta_col].to_numpy(dtype=float)

        logreg_wins, extratrees_wins, ties = count_fold_wins(deltas)
        ci_lower, ci_upper = (
            bootstrap_paired_ci(deltas, random_state=random_state)
            if metric in {"PR_AUC", "MCC"}
            else (float("nan"), float("nan"))
        )
        w_stat, w_p = (
            wilcoxon_paired_test(deltas)
            if metric in {"PR_AUC", "MCC"}
            else (float("nan"), float("nan"))
        )
        effect = (
            rank_biserial_effect_size(deltas)
            if metric in {"PR_AUC", "MCC"}
            else float("nan")
        )

        rows.append({
            "Metric": metric,
            "LogReg_Mean": float(np.mean(lr_vals)),
            "ExtraTrees_Mean": float(np.mean(et_vals)),
            "Mean_Delta": float(np.mean(deltas)),
            "Median_Delta": float(np.median(deltas)),
            "Std_Delta": float(np.std(deltas)),
            "Min_Delta": float(np.min(deltas)),
            "Max_Delta": float(np.max(deltas)),
            "LogReg_Wins": logreg_wins,
            "ExtraTrees_Wins": extratrees_wins,
            "Ties": ties,
            "Bootstrap_CI_Lower": ci_lower,
            "Bootstrap_CI_Upper": ci_upper,
            "Wilcoxon_Stat": w_stat,
            "Wilcoxon_p": w_p,
            "Effect_Size": effect,
            "Effect_Size_Label": (
                effect_size_label(effect)
                if metric in {"PR_AUC", "MCC"} and np.isfinite(effect)
                else ""
            ),
        })

    summary = pd.DataFrame(rows)
    for col in SUMMARY_COLUMNS:
        if col not in summary.columns:
            summary[col] = np.nan
    return summary[SUMMARY_COLUMNS]


def check_benchmark_consistency(
    fold_df: pd.DataFrame,
    expected: Optional[dict] = None,
    tolerance: float = BENCHMARK_TOLERANCE,
) -> dict:
    """
    Compare paired-comparison means against existing benchmark reference values.

    Returns dict with pass/fail status and per-metric deviations.
    """
    expected = expected or BENCHMARK_SANITY_CHECK
    if fold_df.empty:
        return {"passed": False, "message": "No fold results to validate.", "details": []}

    details: list[dict] = []
    all_passed = True

    for model_name, metrics in expected.items():
        prefix = _metric_prefix(model_name)
        for metric, ref_val in metrics.items():
            col = _model_column(prefix, metric)
            computed = float(fold_df[col].mean())
            deviation = computed - ref_val
            passed = abs(deviation) <= tolerance
            if not passed:
                all_passed = False
            details.append({
                "Model": model_name,
                "Metric": metric,
                "Expected": ref_val,
                "Computed": computed,
                "Deviation": deviation,
                "Tolerance": tolerance,
                "Passed": passed,
            })

    message = (
        "Benchmark sanity check passed within tolerance."
        if all_passed
        else "Benchmark sanity check FAILED — computed means differ from reference."
    )
    return {"passed": all_passed, "message": message, "details": details}


def build_tradeoff_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Clinical trade-off summary: Metric | LogReg-L2 | ExtraTrees | Delta."""
    if summary_df.empty:
        return pd.DataFrame(columns=["Metric", "LogReg-L2", "ExtraTrees", "Delta"])

    rows = []
    for _, row in summary_df.iterrows():
        rows.append({
            "Metric": row["Metric"],
            "LogReg-L2": row["LogReg_Mean"],
            "ExtraTrees": row["ExtraTrees_Mean"],
            "Delta": row["Mean_Delta"],
        })
    return pd.DataFrame(rows)
