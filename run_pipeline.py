#!/usr/bin/env python3
"""Servikal kanser ML pipeline CLI — Biopsy-positive outcome prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import PipelineConfig, TARGET_COLUMN
from src.pipeline import (
    run_experiment,
    run_explainability_experiment,
    run_logreg_optuna_experiment,
    run_flaml_challenger_experiment,
    run_paired_finalists_experiment,
    run_parity_check,
    run_threshold_tuning_experiment,
)


def main():
    parser = argparse.ArgumentParser(
        description="Cervical cancer risk pipeline — Biopsy-positive outcome prediction"
    )
    parser.add_argument(
        "--mode",
        choices=["parity", "production"],
        default="production",
        help=(
            "production: fold-safe benchmark (recommended) | "
            "parity: legacy notebook reproduction (global fit)"
        ),
    )
    parser.add_argument(
        "--exclude-dx",
        action="store_true",
        help=(
            "Dx Ablation / Sensitivity Analysis: exclude Dx columns from feature set"
        ),
    )
    parser.add_argument(
        "--dx-ablation",
        action="store_true",
        help=(
            "Run Primary Benchmark (Dx Included) + Dx Ablation (Dx Excluded) "
            "with shared CV splits"
        ),
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Run parity validation only (legacy notebook reproduction)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast mode: Baseline + LogReg-L2 + RandomForest only",
    )
    parser.add_argument(
        "--tune-thresholds",
        action="store_true",
        help=(
            "Run separate finalist threshold tuning stage "
            "(ExtraTrees, LogReg-L2, Stacking; Dx Included only)"
        ),
    )
    parser.add_argument(
        "--paired-finalists",
        action="store_true",
        help=(
            "Run paired LogReg-L2 vs ExtraTrees comparison on shared outer CV folds "
            "(Dx Included only; separate from main benchmark)"
        ),
    )
    parser.add_argument(
        "--explain-final-model",
        action="store_true",
        help=(
            "Run separate LogReg-L2 explainability stage "
            "(OOF SHAP + coefficients; Dx Included only)"
        ),
    )
    parser.add_argument(
        "--optimize-logreg",
        action="store_true",
        help=(
            "Run nested Optuna HPO for LogReg-L2 (C regularization; Dx Included only)"
        ),
    )
    parser.add_argument(
        "--flaml-challenger",
        action="store_true",
        help=(
            "Run nested FLAML AutoML challenger experiment (Dx Included only)"
        ),
    )
    parser.add_argument(
        "--flaml-time-budget",
        type=int,
        default=None,
        help="FLAML time budget per outer fold in seconds (default: 300 prod / 45 fast)",
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=50,
        help="Optuna trials per outer fold (default: 50)",
    )
    parser.add_argument(
        "--threshold-strategy",
        choices=["recall60_mcc", "max_mcc", "max_f1"],
        default=None,
        help="Threshold selection strategy for finalist tuning (default: recall60_mcc)",
    )
    parser.add_argument(
        "--export-ciktilar",
        action="store_true",
        help=(
            "Mevcut results/ dosyalarindan sunum/rapor PNG cikti paketi uret "
            "(ciktilar/ klasoru)"
        ),
    )
    parser.add_argument(
        "--export-eda-preprocessing",
        action="store_true",
        help=(
            "Mevcut veri ve preprocessing mantigindan EDA + preprocessing "
            "PNG cikti paketi uret (ciktilar/eda/ ve ciktilar/preprocessing/)"
        ),
    )
    parser.add_argument(
        "--fix-preprocessing-tables",
        action="store_true",
        help=(
            "ciktilar/preprocessing/ altindaki 4 tablo PNG'sini okunabilirlik "
            "duzeltmesiyle yeniden uret (icerik degismez)"
        ),
    )
    args = parser.parse_args()

    config = PipelineConfig.from_yaml(
        mode=args.mode,
        exclude_dx_columns=args.exclude_dx,
    )
    if args.threshold_strategy is not None:
        config.threshold_strategy = args.threshold_strategy

    if args.export_ciktilar:
        from src.export_ciktilar import run_export_ciktilar

        run_export_ciktilar()
        return

    if args.export_eda_preprocessing:
        from src.export_eda_preprocessing import run_export_eda_preprocessing

        run_export_eda_preprocessing()
        return

    if args.fix_preprocessing_tables:
        from src.export_eda_preprocessing import regenerate_preprocessing_table_fixes

        regenerate_preprocessing_table_fixes()
        return

    if args.check_parity:
        config.mode = "parity"
        result = run_parity_check(config)
        print("Parity validation (legacy — not primary benchmark):")
        print(f"  Target         : {TARGET_COLUMN}")
        print(f"  Rows           : {result['n_rows']} (expected: 856)")
        print(f"  Features       : {result['n_features']}")
        print(f"  Positives      : {result['n_positive']} ({result['positive_rate']:.1%})")
        print(f"  First 5 feats  : {result['feature_columns'][:5]}")
        return

    if args.explain_final_model:
        if args.mode != "production":
            print("Warning: explainability requires production mode; forcing production.")
            config.mode = "production"
        if args.exclude_dx or args.dx_ablation:
            print(
                "Note: explainability runs on Dx Included only; "
                "ignoring --exclude-dx / --dx-ablation."
            )
        run_explainability_experiment(config=config)
        return

    if args.optimize_logreg:
        if args.mode != "production":
            print("Warning: Optuna optimization requires production mode; forcing production.")
            config.mode = "production"
        if args.exclude_dx or args.dx_ablation:
            print(
                "Note: LogReg-L2 optimization runs on Dx Included only; "
                "ignoring --exclude-dx / --dx-ablation."
            )
        run_logreg_optuna_experiment(config=config, n_trials=args.optuna_trials)
        return

    if args.flaml_challenger:
        if args.mode != "production":
            print("Warning: FLAML challenger requires production mode; forcing production.")
            config.mode = "production"
        if args.exclude_dx or args.dx_ablation:
            print(
                "Note: FLAML challenger runs on Dx Included only; "
                "ignoring --exclude-dx / --dx-ablation."
            )
        run_flaml_challenger_experiment(
            config=config,
            fast=args.fast,
            time_budget=args.flaml_time_budget,
        )
        return

    if args.paired_finalists:
        if args.mode != "production":
            print("Warning: paired comparison requires production mode; forcing production.")
            config.mode = "production"
        if args.exclude_dx or args.dx_ablation:
            print(
                "Note: paired comparison runs on Dx Included only; "
                "ignoring --exclude-dx / --dx-ablation."
            )
        run_paired_finalists_experiment(config=config, fast=args.fast)
        return

    if args.tune_thresholds:
        if args.mode != "production":
            print("Warning: threshold tuning requires production mode; forcing production.")
            config.mode = "production"
        if args.exclude_dx or args.dx_ablation:
            print(
                "Note: threshold tuning runs on Dx Included only; "
                "ignoring --exclude-dx / --dx-ablation."
            )
        run_threshold_tuning_experiment(
            config=config,
            fast=args.fast,
            strategy=config.threshold_strategy,
        )
        return

    run_experiment(
        config=config,
        fast=args.fast,
        dx_ablation=args.dx_ablation,
    )


if __name__ == "__main__":
    main()
