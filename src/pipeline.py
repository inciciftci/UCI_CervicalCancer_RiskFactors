from __future__ import annotations

import pandas as pd

from .config import PipelineConfig
from .data_loader import load_raw_data
from .evaluation import (
    compare_models_parity,
    compare_models_production,
    run_dx_ablation,
)
from .preprocessor import CervicalPreprocessor
from .reporting import (
    build_comparison_export,
    paired_comparison_paths,
    print_ablation_comparison,
    print_ablation_excluded,
    print_paired_comparison,
    print_primary_benchmark,
    print_saved_paths,
    print_threshold_tuning,
    print_logreg_optuna_summary,
    print_flaml_challenger_summary,
    result_paths,
    save_comparison_csv,
    save_paired_comparison_csv,
    save_results_csv,
    save_threshold_tuning_csv,
    save_optuna_csv,
    save_flaml_csv,
    threshold_tuning_paths,
    write_markdown_report,
    write_paired_comparison_report,
    write_threshold_tuning_report,
    write_logreg_optuna_report,
    write_flaml_report,
)
from .targets import build_target
from .threshold_tuning import FINALIST_MODELS, tune_threshold_for_finalists
from .model_comparison import run_paired_finalist_comparison
from .explainability import (
    run_logreg_l2_explainability,
    save_explainability_outputs,
)
from .logreg_optuna import N_TRIALS_DEFAULT, optimization_paths, run_nested_logreg_optuna
from .flaml_challenger import (
    TIME_BUDGET_FAST,
    TIME_BUDGET_PRODUCTION,
    flaml_paths,
    run_nested_flaml_challenger,
)


def run_parity_check(config: PipelineConfig | None = None) -> dict:
    """
    Legacy notebook reproduction (parity mode — global fit).

    NOT for primary performance reporting. Use production benchmark instead.
    """
    config = config or PipelineConfig.from_yaml(mode="parity")
    config.mode = "parity"

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    prep.fit(df)
    featured = prep.transform_dataframe(df)
    y = build_target(featured, config)
    X, y, name_map = prep.prepare_xy(featured, y, fit_variance=False)

    return {
        "n_rows": len(X),
        "n_features": X.shape[1],
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "feature_columns": list(X.columns),
        "column_name_map": name_map,
        "X": X,
        "y": y,
    }


def run_experiment(
    config: PipelineConfig | None = None,
    model_names: list[str] | None = None,
    fast: bool = False,
    dx_ablation: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """
    Biopsy-positive outcome prediction benchmark.

    production mode (default for benchmarking): fold-safe preprocessing.
    parity mode: global fit for legacy notebook reproduction only.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    if fast and model_names is None:
        model_names = ["Baseline", "LogReg-L2", "RandomForest"]

    if config.mode == "parity":
        prep.fit(df)
        featured = prep.transform_dataframe(df)
        y_parity = build_target(featured, config)
        X, y_parity, _ = prep.prepare_xy(featured, y_parity, fit_variance=False)
        dx_mode = "excluded" if config.exclude_dx_columns else "included"
        return compare_models_parity(
            X, y_parity, config, model_names=model_names, dx_mode=dx_mode
        )

    paths = result_paths(fast)

    if dx_ablation:
        combined, _comparison = run_dx_ablation(
            df_filtered, y, config, model_names=model_names
        )
        included = combined[combined["Dx_Mode"] == "included"].reset_index(drop=True)
        excluded = combined[combined["Dx_Mode"] == "excluded"].reset_index(drop=True)
        comparison = build_comparison_export(included, excluded)

        print("BIOPSY TARGET — Primary Benchmark + Dx Ablation (production, fold-safe)")
        print(
            "Metrics at threshold=0.5 for MCC/Recall/Specificity/F1; "
            "PR-AUC/ROC-AUC from probabilities."
        )
        print_primary_benchmark(included)
        print_ablation_excluded(excluded)
        print_ablation_comparison(comparison)

        primary_path = save_results_csv(included, paths["included"])
        excluded_path = save_results_csv(excluded, paths["excluded"])
        comparison_path = save_comparison_csv(comparison, paths["comparison"])
        report_path = write_markdown_report(
            included=included,
            excluded=excluded,
            comparison=comparison,
            config=config,
            fast=fast,
            paths=paths,
        )
        print_saved_paths(
            primary=primary_path,
            excluded=excluded_path,
            comparison=comparison_path,
            report=report_path,
        )
        return combined, comparison

    if config.exclude_dx_columns:
        result = compare_models_production(
            df_filtered, y, config, model_names=model_names, dx_mode="excluded"
        )
        print("BIOPSY TARGET — Dx Ablation / Sensitivity Analysis (Dx Excluded)")
        print(
            "Metrics at threshold=0.5 for MCC/Recall/Specificity/F1; "
            "PR-AUC/ROC-AUC from probabilities."
        )
        print_ablation_excluded(result)

        excluded_path = save_results_csv(result, paths["excluded"])
        report_path = write_markdown_report(
            excluded=result,
            config=config,
            fast=fast,
            paths=paths,
        )
        print_saved_paths(excluded=excluded_path, report=report_path)
        return result

    result = compare_models_production(
        df_filtered, y, config, model_names=model_names, dx_mode="included"
    )
    print("BIOPSY TARGET — Primary Benchmark (production — fold-safe, Dx Included)")
    print(
        "Metrics at threshold=0.5 for MCC/Recall/Specificity/F1; "
        "PR-AUC/ROC-AUC from probabilities."
    )
    print_primary_benchmark(result)

    primary_path = save_results_csv(result, paths["included"])
    report_path = write_markdown_report(
        included=result,
        config=config,
        fast=fast,
        paths=paths,
    )
    print_saved_paths(primary=primary_path, report=report_path)
    return result


def run_threshold_tuning_experiment(
    config: PipelineConfig | None = None,
    fast: bool = False,
    strategy: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate finalist threshold tuning stage (Dx Included, production mode).

    Does not modify or overwrite primary benchmark CSVs.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    config.mode = "production"
    config.exclude_dx_columns = False

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    strategy = strategy or config.threshold_strategy
    paths = threshold_tuning_paths(fast)

    print("FINALIST THRESHOLD TUNING — BIOPSY / Dx INCLUDED")
    print(
        f"Strategy: {strategy} | Outer CV: {config.cv_n_splits}x{config.cv_n_repeats} | "
        f"Inner CV: StratifiedKFold(n_splits={config.inner_cv_n_splits})"
    )
    print(f"Finalist models: {', '.join(FINALIST_MODELS)}")

    fold_df, summary_df = tune_threshold_for_finalists(
        df_filtered,
        y,
        config,
        model_names=list(FINALIST_MODELS),
        strategy=strategy,
    )

    print_threshold_tuning(summary_df)

    folds_path = save_threshold_tuning_csv(fold_df, paths["folds"])
    summary_path = save_threshold_tuning_csv(summary_df, paths["summary"])
    report_path = write_threshold_tuning_report(
        summary_df=summary_df,
        fold_df=fold_df,
        config=config,
        strategy=strategy,
        paths=paths,
    )

    print("\nThreshold tuning results saved:")
    print(f"\n  Per-fold:  {folds_path}")
    print(f"  Summary:   {summary_path}")
    print(f"  Report:    {report_path}")

    return fold_df, summary_df


def run_paired_finalists_experiment(
    config: PipelineConfig | None = None,
    fast: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Paired LogReg-L2 vs ExtraTrees comparison on shared outer CV folds.

    Separate analysis — does not modify or overwrite primary benchmark CSVs.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    config.mode = "production"
    config.exclude_dx_columns = False

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    paths = paired_comparison_paths(fast)

    print("PAIRED FINALIST COMPARISON — BIOPSY / Dx INCLUDED")
    print(
        f"Models: LogReg-L2 vs ExtraTrees | "
        f"Outer CV: {config.cv_n_splits}x{config.cv_n_repeats} | "
        f"Threshold: 0.50"
    )

    fold_df, summary_df, sanity = run_paired_finalist_comparison(
        df_filtered, y, config
    )

    print_paired_comparison(summary_df, sanity=sanity)

    folds_path = save_paired_comparison_csv(fold_df, paths["folds"])
    summary_path = save_paired_comparison_csv(summary_df, paths["summary"])
    report_path = write_paired_comparison_report(
        summary_df=summary_df,
        fold_df=fold_df,
        sanity=sanity,
        config=config,
        fast=fast,
        paths=paths,
    )

    print("\nPaired comparison results saved:")
    print(f"\n  Per-fold:  {folds_path}")
    print(f"  Summary:   {summary_path}")
    print(f"  Report:    {report_path}")

    return fold_df, summary_df


def run_explainability_experiment(
    config: PipelineConfig | None = None,
) -> dict:
    """
    Separate explainability stage for final LogReg-L2 (Dx Included).

    Does not modify or overwrite primary benchmark CSVs.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    config.mode = "production"
    config.exclude_dx_columns = False

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    print(
        f"Running explainability | Outer CV: {config.cv_n_splits}x{config.cv_n_repeats} ..."
    )

    raw = run_logreg_l2_explainability(df_filtered, y, config)
    return save_explainability_outputs(raw)


def run_logreg_optuna_experiment(
    config: PipelineConfig | None = None,
    n_trials: int = N_TRIALS_DEFAULT,
) -> dict:
    """
    Nested Optuna HPO for LogReg-L2 (Biopsy / Dx Included).

    Separate analysis — does not modify or overwrite primary benchmark CSVs.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    config.mode = "production"
    config.exclude_dx_columns = False

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    paths = optimization_paths()

    print("LOGREG-L2 — NESTED OPTUNA HPO — BIOPSY / Dx INCLUDED")
    print(
        f"Outer CV: {config.cv_n_splits}x{config.cv_n_repeats} | "
        f"Inner CV: {config.inner_cv_n_splits}-fold | "
        f"Trials / outer fold: {n_trials} | Objective: PR-AUC"
    )

    def _progress(fold_id: int, total: int) -> None:
        print(f"  Outer fold {fold_id}/{total} ...")

    results = run_nested_logreg_optuna(
        df_filtered,
        y,
        config,
        n_trials=n_trials,
        progress_callback=_progress,
    )

    print_logreg_optuna_summary(
        results["comparison"],
        results["stability"],
        results["verdict"],
        n_trials=n_trials,
        config=results["config"],
    )

    sanity = results["sanity"]
    status = "PASSED" if sanity.get("passed") else "FAILED"
    print(f"\nUntuned benchmark sanity check: {status}")
    if not sanity.get("passed"):
        print(f"  {sanity.get('message', '')}")

    save_optuna_csv(results["outer_folds"], paths["outer_folds"])
    save_optuna_csv(results["oof"], paths["oof"])
    save_optuna_csv(results["trials"], paths["trials"])
    save_optuna_csv(results["stability"], paths["stability"])
    save_optuna_csv(results["comparison"], paths["comparison"])
    report_path = write_logreg_optuna_report(
        outer_fold_df=results["outer_folds"],
        comparison_df=results["comparison"],
        stability_df=results["stability"],
        trials_df=results["trials"],
        verdict=results["verdict"],
        sanity=sanity,
        config=results["config"],
        n_trials=n_trials,
        paths=paths,
    )

    print("\nOptimization results saved:")
    print(f"\n  Outer folds:  {paths['outer_folds']}")
    print(f"  OOF preds:    {paths['oof']}")
    print(f"  Trials:       {paths['trials']}")
    print(f"  Stability:    {paths['stability']}")
    print(f"  Comparison:   {paths['comparison']}")
    print(f"  Report:       {report_path}")

    results["paths"] = paths
    results["report_path"] = report_path
    return results


def run_flaml_challenger_experiment(
    config: PipelineConfig | None = None,
    *,
    fast: bool = False,
    time_budget: int | None = None,
) -> dict:
    """
    Nested FLAML AutoML challenger (Biopsy / Dx Included).

    Separate analysis — does not modify or overwrite primary benchmark CSVs.
    """
    config = config or PipelineConfig.from_yaml(mode="production")
    config.mode = "production"
    config.exclude_dx_columns = False

    df = load_raw_data()
    prep = CervicalPreprocessor(config)
    df_filtered = prep._quality_filter(df)
    y = build_target(df_filtered, config)

    paths = flaml_paths()
    budget = time_budget or (TIME_BUDGET_FAST if fast else TIME_BUDGET_PRODUCTION)

    print("FLAML AUTOML CHALLENGER — BIOPSY / Dx INCLUDED")
    print(
        f"Outer CV: {config.cv_n_splits}x"
        f"{1 if fast else config.cv_n_repeats} | "
        f"Inner CV: 5-fold | Time budget / fold: {budget}s | Objective: PR-AUC"
    )

    def _progress(fold_id: int, total: int) -> None:
        print(f"  Outer fold {fold_id}/{total} ...")

    results = run_nested_flaml_challenger(
        df_filtered,
        y,
        config,
        time_budget=budget,
        fast=fast,
        progress_callback=_progress,
    )

    print_flaml_challenger_summary(
        results["paired"],
        results["frequency"],
        results["verdict"],
        time_budget=budget,
        config=results["config"],
        estimator_list=results["estimator_list"],
    )

    sanity = results["sanity"]
    if fast:
        print("\nUntuned benchmark sanity check: SKIPPED (fast mode — 5 folds, not 25)")
    else:
        status = "PASSED" if sanity.get("passed") else "FAILED"
        print(f"\nUntuned benchmark sanity check: {status}")
        if not sanity.get("passed"):
            print(f"  {sanity.get('message', '')}")

    save_flaml_csv(results["outer_folds"], paths["outer_folds"])
    save_flaml_csv(results["oof"], paths["oof"])
    save_flaml_csv(results["frequency"], paths["frequency"])
    save_flaml_csv(results["best_configs"], paths["best_configs"])
    save_flaml_csv(results["comparison"], paths["comparison"])
    save_flaml_csv(results["paired"], paths["paired"])
    if not results["search_history"].empty:
        save_flaml_csv(results["search_history"], paths["search_history"])

    report_path = write_flaml_report(
        outer_fold_df=results["outer_folds"],
        paired_df=results["paired"],
        frequency_df=results["frequency"],
        comparison_df=results["comparison"],
        verdict=results["verdict"],
        sanity=sanity,
        config=results["config"],
        time_budget=budget,
        fast=fast,
        estimator_list=results["estimator_list"],
        paths=paths,
    )

    print("\nFLAML challenger results saved:")
    print(f"\n  Outer folds:     {paths['outer_folds']}")
    print(f"  OOF preds:       {paths['oof']}")
    print(f"  Selection freq:  {paths['frequency']}")
    print(f"  Best configs:    {paths['best_configs']}")
    print(f"  Comparison:      {paths['comparison']}")
    print(f"  Paired:          {paths['paired']}")
    print(f"  Search history:  {paths['search_history']}")
    print(f"  Report:          {report_path}")

    results["paths"] = paths
    results["report_path"] = report_path
    return results
