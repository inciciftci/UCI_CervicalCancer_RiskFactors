from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from flaml import AutoML
from flaml.automl.model import (
    CatBoostEstimator,
    ExtraTreesEstimator,
    LGBMEstimator,
    RandomForestEstimator,
    XGBoostSklearnEstimator,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import PipelineConfig
from .evaluation import _iter_cv_splits, _make_cv
from .logreg_optuna import (
    BENCHMARK_TOLERANCE,
    UNTUNED_BENCHMARK_REFERENCE,
    check_untuned_benchmark_consistency,
    load_untuned_fold_records,
    merge_untuned_records,
)
from .model_comparison import (
    bootstrap_paired_ci,
    count_fold_wins,
    effect_size_label,
    rank_biserial_effect_size,
    wilcoxon_paired_test,
)
from .models import fold_scale_pos_weight
from .preprocessor import CervicalPreprocessor, validate_feature_matrix
from .threshold_tuning import (
    _fit_fold_preprocessor,
    _safe_inner_n_splits,
    get_positive_proba,
    metrics_at_threshold,
)

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

logger = logging.getLogger(__name__)

CLASSIFICATION_THRESHOLD = 0.50
TIME_BUDGET_PRODUCTION = 300
TIME_BUDGET_FAST = 45
INNER_CV_SPLITS = 5

BASE_ESTIMATOR_LIST = ("lgbm", "xgboost", "rf", "extra_tree")

OPTUNA_REFERENCE = {
    "PR_AUC": 0.1758,
    "MCC": 0.1871,
    "Recall": 0.4582,
    "Specificity": 0.8345,
    "Precision": 0.1630,
    "F1": 0.2386,
    "ROC_AUC": 0.6546,
    "Balanced_Accuracy": 0.6463,
}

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
    "Best_Estimator",
    "Best_Config",
    "FLAML_Best_Internal_PR_AUC",
    "Search_Time_Seconds",
    "Best_Iteration",
    "Outer_PR_AUC",
    "Outer_MCC",
    "Outer_Recall",
    "Outer_Specificity",
    "Outer_Precision",
    "Outer_F1",
    "Outer_ROC_AUC",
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
    "Best_Estimator",
]

FREQUENCY_COLUMNS = [
    "Estimator",
    "N_Selected",
    "Selection_Rate",
    "Mean_Outer_PR_AUC_when_selected",
]

PAIRED_COLUMNS = [
    "Metric",
    "LogReg_Mean",
    "FLAML_Mean",
    "Mean_Delta",
    "Median_Delta",
    "LogReg_Std",
    "FLAML_Std",
    "FLAML_Wins",
    "LogReg_Wins",
    "Ties",
    "Bootstrap_CI_Lower",
    "Bootstrap_CI_Upper",
    "Wilcoxon_Stat",
    "Wilcoxon_p",
    "Effect_Size",
    "Effect_Size_Label",
]

SUMMARY_COMPARISON_COLUMNS = [
    "Model",
    "PR_AUC",
    "MCC",
    "Recall",
    "Specificity",
    "Precision",
    "F1",
    "ROC_AUC",
    "Balanced_Accuracy",
    "Accuracy",
]


@dataclass
class FLAMLFoldContext:
    train_df: pd.DataFrame
    y_train: pd.Series
    config: PipelineConfig
    random_state: int


_FOLD_CONTEXT: Optional[FLAMLFoldContext] = None


def get_flaml_fold_context() -> FLAMLFoldContext:
    if _FOLD_CONTEXT is None:
        raise RuntimeError("FLAML fold context not set.")
    return _FOLD_CONTEXT


def set_flaml_fold_context(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
    random_state: int,
) -> None:
    global _FOLD_CONTEXT
    _FOLD_CONTEXT = FLAMLFoldContext(
        train_df=train_df.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        config=config,
        random_state=random_state,
    )


def clear_flaml_fold_context() -> None:
    global _FOLD_CONTEXT
    _FOLD_CONTEXT = None


def flaml_results_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "results" / "flaml"


def flaml_paths() -> dict[str, Path]:
    base = flaml_results_dir()
    return {
        "outer_folds": base / "flaml_outer_folds.csv",
        "oof": base / "flaml_oof_predictions.csv",
        "frequency": base / "flaml_model_selection_frequency.csv",
        "best_configs": base / "flaml_best_configs.csv",
        "comparison": base / "flaml_vs_logreg_comparison.csv",
        "paired": base / "flaml_paired_comparison.csv",
        "search_history": base / "flaml_search_history.csv",
        "report": base / "flaml_report.md",
        "logs": base / "logs",
    }


def _fold_repeat_labels(fold_id: int, n_splits: int) -> tuple[int, int]:
    idx = fold_id - 1
    repeat = idx // n_splits + 1
    fold = idx % n_splits + 1
    return repeat, fold


def flaml_seed(config: PipelineConfig, fold_id: int) -> int:
    return int(config.random_state + fold_id * 1000)


def _indices_from_X(X) -> np.ndarray:
    arr = np.asarray(X)
    if arr.ndim == 1:
        return arr.astype(int)
    return arr[:, 0].astype(int)


def _sanitize_config(config: dict) -> dict:
    """Convert numpy scalars to native Python for JSON/CSV export."""
    out: dict[str, Any] = {}
    for key, val in config.items():
        if isinstance(val, (np.integer, np.floating)):
            out[key] = val.item()
        else:
            out[key] = val
    return out


class IndexProxyModel(BaseEstimator, ClassifierMixin):
    """Sklearn wrapper: X[:,0] are row indices into outer-train raw DataFrame."""

    def __init__(
        self,
        prep: CervicalPreprocessor,
        model,
        train_df: pd.DataFrame,
        y_train: pd.Series,
    ):
        self.prep = prep
        self.model = model
        self.train_df = train_df
        self.y_train = y_train
        self.classes_ = getattr(model, "classes_", np.array([0, 1]))

    def _transform_indices(self, indices: np.ndarray) -> pd.DataFrame:
        val_df = self.train_df.iloc[indices]
        y_val = self.y_train.iloc[indices]
        featured = self.prep.transform_dataframe(val_df)
        X_val, _, _ = self.prep.prepare_xy(
            featured, y_val, fitted_columns=self.prep.feature_columns_
        )
        return X_val

    def predict_proba(self, X):
        indices = _indices_from_X(X)
        X_val = self._transform_indices(indices)
        return self.model.predict_proba(X_val)

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= CLASSIFICATION_THRESHOLD).astype(int)


class FoldSafeMixin:
    """Mixin: fold-safe domain preprocessing inside each FLAML CV training split."""

    def _preprocess(self, X):
        arr = np.asarray(X)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def _apply_imbalance_params(self, params: dict, y_aligned: pd.Series) -> dict:
        params = params.copy()
        ratio = fold_scale_pos_weight(y_aligned)
        est_cls = self.estimator_class
        if LGBMClassifier is not None and est_cls is LGBMClassifier:
            params["scale_pos_weight"] = ratio
            params.setdefault("verbose", -1)
        elif XGBClassifier is not None and est_cls is XGBClassifier:
            params["scale_pos_weight"] = ratio
            params.setdefault("eval_metric", "aucpr")
            params.pop("verbosity", None)
            params.setdefault("verbosity", 0)
        elif CatBoostClassifier is not None and est_cls is CatBoostClassifier:
            params["class_weights"] = [1.0, ratio]
            params.setdefault("verbose", False)
        elif est_cls in (RandomForestClassifier, ExtraTreesClassifier):
            params["class_weight"] = "balanced_subsample"
        params.setdefault("random_state", get_flaml_fold_context().random_state)
        params.setdefault("n_jobs", -1)
        return params

    def _fit(self, X_train, y_train, **kwargs):
        start = time.time()
        ctx = get_flaml_fold_context()
        indices = _indices_from_X(X_train)

        inner_train_df = ctx.train_df.iloc[indices]
        y_inner = ctx.y_train.iloc[indices]

        prep = CervicalPreprocessor(ctx.config)
        prep.fit(inner_train_df, y_inner)
        featured_train = prep.transform_dataframe(inner_train_df)
        X_prep, y_aligned, _ = prep.prepare_xy(
            featured_train, y_inner, fit_variance=True
        )

        params = self.config2params(dict(self.params))
        params = self._apply_imbalance_params(params, y_aligned)
        model = self.estimator_class(**params)
        model.fit(X_prep, y_aligned)

        self._model = IndexProxyModel(prep, model, ctx.train_df, ctx.y_train)
        return time.time() - start


class FoldSafeLGBMEstimator(FoldSafeMixin, LGBMEstimator):
    pass


class FoldSafeXGBoostEstimator(FoldSafeMixin, XGBoostSklearnEstimator):
    pass


class FoldSafeRandomForestEstimator(FoldSafeMixin, RandomForestEstimator):
    pass


class FoldSafeExtraTreesEstimator(FoldSafeMixin, ExtraTreesEstimator):
    pass


class FoldSafeCatBoostEstimator(FoldSafeMixin, CatBoostEstimator):
    pass


FOLDSAFE_ESTIMATOR_CLASSES = {
    "lgbm": FoldSafeLGBMEstimator,
    "xgboost": FoldSafeXGBoostEstimator,
    "rf": FoldSafeRandomForestEstimator,
    "extra_tree": FoldSafeExtraTreesEstimator,
    "catboost": FoldSafeCatBoostEstimator,
}

ORIGINAL_ESTIMATOR_CLASSES = {
    "lgbm": LGBMEstimator,
    "xgboost": XGBoostSklearnEstimator,
    "rf": RandomForestEstimator,
    "extra_tree": ExtraTreesEstimator,
    "catboost": CatBoostEstimator,
}


def resolve_estimator_list() -> list[str]:
    estimators = list(BASE_ESTIMATOR_LIST)
    if CatBoostClassifier is not None:
        estimators.append("catboost")
    available = []
    for name in estimators:
        if name == "lgbm" and LGBMClassifier is None:
            continue
        if name == "xgboost" and XGBClassifier is None:
            continue
        if name == "catboost" and CatBoostClassifier is None:
            continue
        if name in FOLDSAFE_ESTIMATOR_CLASSES:
            available.append(name)
    if not available:
        raise RuntimeError("No supported FLAML estimators available in this environment.")
    return available


@contextmanager
def use_foldsafe_estimators():
    """Temporarily patch FLAML task registry with fold-safe estimator classes."""
    from flaml.automl.task.factory import task_factory

    task = task_factory("classification")
    _ = task.estimators
    backup = dict(task._estimators)
    for name in resolve_estimator_list():
        task._estimators[name] = FOLDSAFE_ESTIMATOR_CLASSES[name]
    try:
        yield
    finally:
        task._estimators = backup


def flaml_pr_auc_metric(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val=None,
    weight_train=None,
    config=None,
    groups_val=None,
    groups_train=None,
    *args,
    **kwargs,
):
    """
    FLAML custom metric: minimize (1 - PR-AUC) using positive-class probabilities.

    X_val / X_train are index arrays; estimator is a fold-safe FLAML wrapper.
    """
    proba = estimator.predict_proba(X_val)
    scores = proba[:, 1] if proba.ndim == 2 else proba
    ap = float(average_precision_score(y_val, scores))
    return 1.0 - ap, {"pr_auc": ap}


def build_outer_sklearn_model(
    estimator_name: str,
    config: dict,
    y_train: pd.Series,
    random_state: int,
):
    """Build sklearn model from FLAML best_config for full outer-train refit."""
    if estimator_name not in ORIGINAL_ESTIMATOR_CLASSES:
        raise ValueError(f"Unsupported estimator: {estimator_name}")

    clean_config = _sanitize_config(config)
    flaml_est = ORIGINAL_ESTIMATOR_CLASSES[estimator_name](
        task="binary", **clean_config
    )
    params = flaml_est.config2params(dict(flaml_est.params))

    ratio = fold_scale_pos_weight(y_train)
    est_cls = flaml_est.estimator_class

    if LGBMClassifier is not None and est_cls is LGBMClassifier:
        params["scale_pos_weight"] = ratio
        params["verbose"] = -1
    elif XGBClassifier is not None and est_cls is XGBClassifier:
        params["scale_pos_weight"] = ratio
        params["eval_metric"] = "aucpr"
        params["verbosity"] = 0
    elif CatBoostClassifier is not None and est_cls is CatBoostClassifier:
        params["class_weights"] = [1.0, ratio]
        params["verbose"] = False
    elif est_cls in (RandomForestClassifier, ExtraTreesClassifier):
        params["class_weight"] = "balanced_subsample"

    params.setdefault("random_state", random_state)
    params.setdefault("n_jobs", -1)
    return est_cls(**params)


def evaluate_outer_fold(
    config: PipelineConfig,
    train_df: pd.DataFrame,
    y_train: pd.Series,
    test_df: pd.DataFrame,
    y_test: pd.Series,
    estimator_name: str,
    best_config: dict,
    random_state: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Fit best FLAML config on full outer train; score outer validation."""
    X_train, y_train_aligned, X_test, y_test_aligned = _fit_fold_preprocessor(
        config, train_df, y_train, test_df, y_test
    )
    model = build_outer_sklearn_model(
        estimator_name, best_config, y_train_aligned, random_state
    )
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


def _logreg_metric_column(metric: str) -> str:
    mapping = {
        "PR_AUC": "LogReg_PR_AUC",
        "MCC": "LogReg_MCC",
        "Recall": "LogReg_Recall",
        "Specificity": "LogReg_Specificity",
        "Precision": "LogReg_Precision",
        "F1": "LogReg_F1",
        "ROC_AUC": "LogReg_ROC_AUC",
        "Balanced_Accuracy": "LogReg_Balanced_Accuracy",
    }
    return mapping.get(metric, "")


def _flaml_metric_column(metric: str) -> str:
    if metric == "PR_AUC":
        return "Outer_PR_AUC"
    if metric == "ROC_AUC":
        return "Outer_ROC_AUC"
    return f"Outer_{metric}"


def aggregate_model_selection_frequency(outer_fold_df: pd.DataFrame) -> pd.DataFrame:
    n_folds = len(outer_fold_df)
    if n_folds == 0:
        return pd.DataFrame(columns=FREQUENCY_COLUMNS)

    freq = (
        outer_fold_df.groupby("Best_Estimator", as_index=False)
        .agg(
            N_Selected=("Fold_ID", "count"),
            Mean_Outer_PR_AUC_when_selected=("Outer_PR_AUC", "mean"),
        )
        .assign(Selection_Rate=lambda d: d["N_Selected"] / n_folds)
        .rename(columns={"Best_Estimator": "Estimator"})
        .sort_values("N_Selected", ascending=False)
        .reset_index(drop=True)
    )
    return freq[FREQUENCY_COLUMNS]


def aggregate_best_configs(outer_fold_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, row in outer_fold_df.iterrows():
        try:
            cfg = json.loads(row["Best_Config"])
        except (json.JSONDecodeError, TypeError):
            cfg = {}
        flat = {"Fold_ID": row["Fold_ID"], "Best_Estimator": row["Best_Estimator"]}
        for k, v in cfg.items():
            flat[k] = v
        rows.append(flat)
    return pd.DataFrame(rows)


def aggregate_paired_comparison(
    outer_fold_df: pd.DataFrame,
    logreg_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    merged = outer_fold_df.merge(logreg_df, on="Fold_ID", how="inner")
    rows: list[dict] = []

    for metric in COMPARISON_METRICS:
        logreg_col = f"LogReg_{metric}" if f"LogReg_{metric}" in merged.columns else f"Untuned_{metric}"
        flaml_col = _flaml_metric_column(metric)
        if logreg_col not in merged.columns or flaml_col not in merged.columns:
            continue

        logreg_vals = merged[logreg_col].to_numpy(dtype=float)
        flaml_vals = merged[flaml_col].to_numpy(dtype=float)
        deltas = flaml_vals - logreg_vals

        flaml_wins, logreg_wins, ties = count_fold_wins(deltas)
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
                "LogReg_Mean": float(np.mean(logreg_vals)),
                "FLAML_Mean": float(np.mean(flaml_vals)),
                "Mean_Delta": float(np.mean(deltas)),
                "Median_Delta": float(np.median(deltas)),
                "LogReg_Std": float(np.std(logreg_vals)),
                "FLAML_Std": float(np.std(flaml_vals)),
                "FLAML_Wins": flaml_wins,
                "LogReg_Wins": logreg_wins,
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
    for col in PAIRED_COLUMNS:
        if col not in summary.columns:
            summary[col] = np.nan
    return summary[PAIRED_COLUMNS]


def aggregate_summary_comparison(
    outer_fold_df: pd.DataFrame,
    logreg_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> pd.DataFrame:
    """Three-row summary: Untuned LogReg, Optuna LogReg (reference), FLAML."""
    rows: list[dict] = []

    logreg_means = {}
    for metric in COMPARISON_METRICS:
        col = _logreg_metric_column(metric)
        if col in logreg_df.columns:
            logreg_means[metric] = float(logreg_df[col].mean())
        elif f"Untuned_{metric}" in logreg_df.columns:
            logreg_means[metric] = float(logreg_df[f"Untuned_{metric}"].mean())
        else:
            logreg_means[metric] = UNTUNED_BENCHMARK_REFERENCE.get(metric, float("nan"))

    rows.append({"Model": "Untuned LogReg-L2", **logreg_means})
    rows.append({"Model": "Optuna LogReg-L2 (reference)", **OPTUNA_REFERENCE})

    flaml_means = {}
    for metric in COMPARISON_METRICS:
        flaml_col = _flaml_metric_column(metric)
        if flaml_col in outer_fold_df.columns:
            flaml_means[metric] = float(outer_fold_df[flaml_col].mean())
        else:
            flaml_means[metric] = float("nan")
    rows.append({"Model": "FLAML Challenger", **flaml_means})

    summary = pd.DataFrame(rows)
    for col in SUMMARY_COMPARISON_COLUMNS:
        if col not in summary.columns:
            summary[col] = np.nan
    return summary[SUMMARY_COMPARISON_COLUMNS]


def determine_flaml_verdict(paired_df: pd.DataFrame) -> str:
    if paired_df.empty:
        return "NO MEANINGFUL IMPROVEMENT"

    pr_row = paired_df.loc[paired_df["Metric"] == "PR_AUC"].iloc[0]
    mcc_row = paired_df.loc[paired_df["Metric"] == "MCC"].iloc[0]
    recall_row = paired_df.loc[paired_df["Metric"] == "Recall"].iloc[0]

    pr_delta = float(pr_row["Mean_Delta"])
    mcc_delta = float(mcc_row["Mean_Delta"])
    recall_delta = float(recall_row["Mean_Delta"])
    pr_ci_low = float(pr_row["Bootstrap_CI_Lower"])
    flaml_wins = int(pr_row["FLAML_Wins"])

    if pr_delta < -0.005:
        return "PERFORMANCE DECREASE"
    if pr_delta >= 0.01 and flaml_wins >= 15 and pr_ci_low > 0:
        return "CLEAR IMPROVEMENT"
    if pr_delta >= 0.005:
        return "MODERATE IMPROVEMENT"
    if pr_delta >= 0.003 or (pr_delta > 0 and mcc_delta >= 0 and recall_delta >= -0.02):
        return "MODERATE IMPROVEMENT"
    if abs(pr_delta) < 0.003 and mcc_delta <= 0 and recall_delta <= 0:
        return "NO MEANINGFUL IMPROVEMENT"
    if pr_delta > 0:
        return "MODERATE IMPROVEMENT"
    return "NO MEANINGFUL IMPROVEMENT"


def run_flaml_outer_fold_search(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
    fold_id: int,
    time_budget: int,
    log_dir: Path,
) -> dict:
    """Run FLAML AutoML on outer train only with fold-safe inner CV preprocessing."""
    train_df = train_df.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    n_inner = _safe_inner_n_splits(y_train, INNER_CV_SPLITS)

    set_flaml_fold_context(train_df, y_train, config, config.random_state)
    X_dummy = np.arange(len(train_df), dtype=float).reshape(-1, 1)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"fold_{fold_id}.log"

    settings = {
        "task": "classification",
        "metric": flaml_pr_auc_metric,
        "eval_method": "cv",
        "n_splits": n_inner,
        "split_type": "stratified",
        "time_budget": time_budget,
        "estimator_list": resolve_estimator_list(),
        "log_file_name": str(log_file),
        "seed": flaml_seed(config, fold_id),
        "verbose": 0,
        "retrain_full": False,
    }

    start = time.time()
    automl = AutoML()
    with use_foldsafe_estimators():
        automl.fit(X_dummy, y_train, **settings)
    search_time = time.time() - start

    best_inner_pr_auc = float(1.0 - automl.best_loss) if automl.best_loss is not None else float("nan")
    best_config = _sanitize_config(automl.best_config or {})
    history_rows = []
    for iteration, record in automl.config_history.items():
        est_name, est_config, elapsed = record
        history_rows.append(
            {
                "Fold_ID": fold_id,
                "Iteration": int(iteration),
                "Estimator": est_name,
                "Elapsed_Time_Seconds": float(elapsed),
                "Config_JSON": json.dumps(_sanitize_config(est_config)),
            }
        )

    clear_flaml_fold_context()

    return {
        "best_estimator": automl.best_estimator,
        "best_config": best_config,
        "best_inner_pr_auc": best_inner_pr_auc,
        "search_time_seconds": search_time,
        "best_iteration": int(getattr(automl, "best_iteration", 0) or 0),
        "history_rows": history_rows,
    }


def run_nested_flaml_challenger(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
    *,
    time_budget: int = TIME_BUDGET_PRODUCTION,
    fast: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    Leakage-safe nested FLAML AutoML challenger (Biopsy / Dx Included).

    Outer: RepeatedStratifiedKFold. Inner (FLAML): 5-fold stratified CV with
    domain preprocessing fit on each inner train split only (index-proxy wrapper).
    """
    if fast:
        config = PipelineConfig.from_yaml(
            mode="production",
            exclude_dx_columns=False,
            random_state=config.random_state,
            cv_n_splits=config.cv_n_splits,
            cv_n_repeats=1,
        )
        time_budget = min(time_budget, TIME_BUDGET_FAST)
    else:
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
    paths = flaml_paths()
    log_dir = paths["logs"]

    outer_rows: list[dict] = []
    oof_rows: list[dict] = []
    history_rows: list[dict] = []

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

        search_result = run_flaml_outer_fold_search(
            train_df,
            y_train,
            config,
            fold_id,
            time_budget,
            log_dir,
        )

        best_estimator = search_result["best_estimator"]
        best_config = search_result["best_config"]

        outer_metrics, proba = evaluate_outer_fold(
            config,
            train_df,
            y_train,
            test_df,
            y_test,
            best_estimator,
            best_config,
            config.random_state,
        )

        outer_rows.append(
            {
                "Repeat": repeat,
                "Fold": fold,
                "Fold_ID": fold_id,
                "Best_Estimator": best_estimator,
                "Best_Config": json.dumps(best_config),
                "FLAML_Best_Internal_PR_AUC": search_result["best_inner_pr_auc"],
                "Search_Time_Seconds": search_result["search_time_seconds"],
                "Best_Iteration": search_result["best_iteration"],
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
                    "Best_Estimator": best_estimator,
                }
            )

        history_rows.extend(search_result["history_rows"])

    outer_fold_df = pd.DataFrame(outer_rows)
    for col in OUTER_FOLD_COLUMNS:
        if col not in outer_fold_df.columns:
            outer_fold_df[col] = np.nan
    outer_fold_df = outer_fold_df[OUTER_FOLD_COLUMNS]

    oof_df = pd.DataFrame(oof_rows)[OOF_COLUMNS]
    history_df = pd.DataFrame(history_rows)
    frequency_df = aggregate_model_selection_frequency(outer_fold_df)
    best_configs_df = aggregate_best_configs(outer_fold_df)

    logreg_df = merge_untuned_records(df_raw, y, config, cv=cv_obj)
    paired_df = aggregate_paired_comparison(
        outer_fold_df, logreg_df, random_state=config.random_state
    )
    comparison_df = aggregate_summary_comparison(outer_fold_df, logreg_df, paired_df)
    sanity = check_untuned_benchmark_consistency(logreg_df)
    verdict = determine_flaml_verdict(paired_df)

    return {
        "outer_folds": outer_fold_df,
        "oof": oof_df,
        "frequency": frequency_df,
        "best_configs": best_configs_df,
        "comparison": comparison_df,
        "paired": paired_df,
        "search_history": history_df,
        "logreg_folds": logreg_df,
        "sanity": sanity,
        "verdict": verdict,
        "config": config,
        "time_budget": time_budget,
        "fast": fast,
        "estimator_list": resolve_estimator_list(),
    }
