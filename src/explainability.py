from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import PipelineConfig
from .evaluation import _iter_cv_splits, _make_cv
from .model_comparison import _fold_repeat_labels
from .models import clone_model_for_fold, get_model_zoo
from .preprocessor import CervicalPreprocessor, validate_feature_matrix
from .threshold_tuning import get_positive_proba

FINAL_MODEL = "LogReg-L2"
DECISION_THRESHOLD = 0.50
DX_MODE = "included"

DX_FEATURES = ("Dx", "Dx_Cancer", "Dx_CIN", "Dx_HPV")
MISSINGNESS_FEATURES = (
    "std_section_answered",
    "smokes_answered",
    "hormonal_answered",
    "iud_answered",
)
CONTINUOUS_DEPENDENCE_CANDIDATES = (
    "Age",
    "Sexual_activity_duration",
    "Number_of_sexual_partners",
    "Num_of_pregnancies",
    "Smokes_years",
    "Smoking_years_ratio",
    "Hormonal_Contraceptives_years",
    "IUD_years",
    "std_duration",
    "std_recent",
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EXPLAINABILITY_DIR = RESULTS_DIR / "explainability"

MODEL_CONTEXT = {
    "PR_AUC": 0.1840,
    "MCC": 0.1705,
    "Recall": 0.4582,
    "Specificity": 0.8180,
    "F1": 0.2239,
}


def explainability_paths() -> dict[str, Path]:
    base = EXPLAINABILITY_DIR
    return {
        "dir": base,
        "shap_global": base / "logreg_l2_shap_global.csv",
        "coefficients": base / "logreg_l2_coefficients.csv",
        "coefficient_stability": base / "logreg_l2_coefficient_stability.csv",
        "shap_vs_coefficients": base / "logreg_l2_shap_vs_coefficients.csv",
        "local_explanations": base / "logreg_l2_local_explanations.csv",
        "false_negative_shap": base / "logreg_l2_false_negative_shap.csv",
        "shap_records": base / "logreg_l2_shap_records.csv",
        "beeswarm": base / "logreg_l2_shap_beeswarm.png",
        "global_importance": base / "logreg_l2_shap_global_importance.png",
        "report": base / "logreg_l2_explainability_report.md",
    }


def _coefficient_direction(coef: float) -> str:
    if coef > 0:
        return "positive (higher log-odds of Biopsy=1)"
    if coef < 0:
        return "negative (lower log-odds of Biopsy=1)"
    return "zero"


def _extract_pipeline_coefs(model, feature_names: list[str]) -> np.ndarray:
    clf = model.named_steps["clf"]
    coefs = np.asarray(clf.coef_[0], dtype=float)
    if len(coefs) != len(feature_names):
        raise ValueError(
            f"Coefficient count ({len(coefs)}) != feature count ({len(feature_names)})"
        )
    return coefs


def _compute_fold_shap(
    model,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
) -> np.ndarray:
    """Out-of-fold SHAP for positive class (Biopsy=1) on scaled linear model."""
    scaler = model.named_steps["sc"]
    clf = model.named_steps["clf"]
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    explainer = shap.LinearExplainer(
        clf,
        X_train_scaled,
        feature_perturbation="interventional",
    )
    shap_values = explainer.shap_values(X_val_scaled)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)
    return shap_values


def run_logreg_l2_explainability(
    df_raw: pd.DataFrame,
    y: pd.Series,
    config: PipelineConfig,
    cv=None,
) -> dict:
    """
    Leakage-safe explainability for final LogReg-L2 (Dx Included, threshold=0.50).

    SHAP and coefficients are computed per outer fold on validation observations only.
    """
    cfg = PipelineConfig.from_yaml(
        mode=config.mode,
        exclude_dx_columns=False,
        random_state=config.random_state,
        cv_n_splits=config.cv_n_splits,
        cv_n_repeats=config.cv_n_repeats,
    )
    cfg.mode = "production"

    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    model_template = get_model_zoo(float(neg_pos), cfg.random_state)[FINAL_MODEL]
    cv_obj = _make_cv(cfg, cv)
    splits = _iter_cv_splits(df_raw, y, cv_obj)

    shap_rows: list[dict] = []
    coef_rows: list[dict] = []
    oof_rows: list[dict] = []

    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        repeat, fold = _fold_repeat_labels(fold_id, cfg.cv_n_splits)

        train_df = df_raw.iloc[train_idx]
        test_df = df_raw.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        prep = CervicalPreprocessor(cfg)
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
            X_train, X_test, leakage_columns=cfg.leakage_columns
        )

        model = clone_model_for_fold(
            FINAL_MODEL, model_template, y_train_aligned, cfg.random_state
        )
        model.fit(X_train, y_train_aligned)

        feature_names = list(X_train.columns)
        coefs = _extract_pipeline_coefs(model, feature_names)
        for feat, coef in zip(feature_names, coefs):
            coef_rows.append(
                {
                    "Repeat": repeat,
                    "Fold": fold,
                    "Fold_ID": fold_id,
                    "Feature": feat,
                    "Coefficient": coef,
                }
            )

        shap_matrix = _compute_fold_shap(model, X_train, X_test)
        if shap_matrix.shape != (len(X_test), len(feature_names)):
            raise ValueError(
                f"SHAP shape {shap_matrix.shape} != "
                f"({len(X_test)}, {len(feature_names)})"
            )

        proba = get_positive_proba(model, X_test)
        pred = (proba >= DECISION_THRESHOLD).astype(int)

        for i in range(len(X_test)):
            row_idx = int(test_idx[i])
            for j, feat in enumerate(feature_names):
                shap_rows.append(
                    {
                        "Original_Row_Index": row_idx,
                        "Repeat": repeat,
                        "Fold": fold,
                        "Fold_ID": fold_id,
                        "Feature": feat,
                        "SHAP_Value": float(shap_matrix[i, j]),
                        "Feature_Value": float(X_test.iloc[i, j]),
                    }
                )
            oof_rows.append(
                {
                    "Original_Row_Index": row_idx,
                    "Repeat": repeat,
                    "Fold": fold,
                    "Fold_ID": fold_id,
                    "True_Label": int(y_test_aligned.iloc[i]),
                    "Predicted_Probability": float(proba[i]),
                    "Predicted_Class": int(pred[i]),
                }
            )

    shap_records = pd.DataFrame(shap_rows)
    coef_fold_df = pd.DataFrame(coef_rows)
    oof_df = pd.DataFrame(oof_rows)

    return {
        "shap_records": shap_records,
        "coef_fold_df": coef_fold_df,
        "oof_df": oof_df,
        "config": cfg,
    }


def aggregate_shap_global(shap_records: pd.DataFrame) -> pd.DataFrame:
    """Global SHAP importance from repeated-CV out-of-fold records."""
    if shap_records.empty:
        return pd.DataFrame(
            columns=["Rank", "Feature", "Mean_Abs_SHAP", "Mean_SHAP", "SHAP_Std"]
        )

    grouped = (
        shap_records.groupby("Feature", as_index=False)
        .agg(
            Mean_Abs_SHAP=("SHAP_Value", lambda s: float(np.mean(np.abs(s)))),
            Mean_SHAP=("SHAP_Value", "mean"),
            SHAP_Std=("SHAP_Value", "std"),
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    grouped.insert(0, "Rank", range(1, len(grouped) + 1))
    return grouped


def aggregate_observation_level_shap(shap_records: pd.DataFrame) -> pd.DataFrame:
    """Mean SHAP per original observation across repeated validation appearances."""
    return (
        shap_records.groupby(["Original_Row_Index", "Feature"], as_index=False)
        .agg(
            Mean_SHAP=("SHAP_Value", "mean"),
            Mean_Abs_SHAP=("SHAP_Value", lambda s: float(np.mean(np.abs(s)))),
            N_Appearances=("SHAP_Value", "count"),
        )
    )


def build_coefficient_table(coef_fold_df: pd.DataFrame) -> pd.DataFrame:
    """CV-averaged coefficients and odds ratios."""
    if coef_fold_df.empty:
        return pd.DataFrame(
            columns=["Rank", "Feature", "Coefficient", "Odds_Ratio", "Direction"]
        )

    grouped = (
        coef_fold_df.groupby("Feature", as_index=False)
        .agg(Coefficient=("Coefficient", "mean"))
        .assign(
            Abs_Coefficient=lambda d: d["Coefficient"].abs(),
            Odds_Ratio=lambda d: np.exp(d["Coefficient"]),
            Direction=lambda d: d["Coefficient"].map(_coefficient_direction),
        )
        .sort_values("Abs_Coefficient", ascending=False)
        .reset_index(drop=True)
    )
    grouped.insert(0, "Rank", range(1, len(grouped) + 1))
    return grouped[
        ["Rank", "Feature", "Coefficient", "Abs_Coefficient", "Odds_Ratio", "Direction"]
    ]


def build_coefficient_stability(coef_fold_df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature coefficient stability across outer folds."""
    if coef_fold_df.empty:
        return pd.DataFrame()

    rows = []
    for feat, grp in coef_fold_df.groupby("Feature"):
        coefs = grp["Coefficient"].to_numpy(dtype=float)
        n_pos = int((coefs > 0).sum())
        n_neg = int((coefs < 0).sum())
        n_zero = int((coefs == 0).sum())
        n_folds = len(coefs)
        if n_pos >= n_folds * 0.8:
            stability = "stable positive"
        elif n_neg >= n_folds * 0.8:
            stability = "stable negative"
        elif abs(n_pos - n_neg) <= 2:
            stability = "direction unstable"
        else:
            stability = "mixed"
        rows.append(
            {
                "Feature": feat,
                "Coefficient_Mean": float(np.mean(coefs)),
                "Coefficient_Std": float(np.std(coefs)),
                "Coefficient_Median": float(np.median(coefs)),
                "Positive_Fold_Rate": n_pos / n_folds,
                "Negative_Fold_Rate": n_neg / n_folds,
                "Zero_Fold_Rate": n_zero / n_folds,
                "N_Folds_Present": n_folds,
                "Direction_Stability": stability,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "Coefficient_Mean", key=abs, ascending=False
    ).reset_index(drop=True)


def build_shap_vs_coefficients(
    shap_global: pd.DataFrame,
    coef_table: pd.DataFrame,
    coef_stability: pd.DataFrame,
    top_n: int = 15,
) -> pd.DataFrame:
    top_features = shap_global.head(top_n)["Feature"].tolist()
    shap_map = shap_global.set_index("Feature")
    coef_map = coef_table.set_index("Feature")
    stab_map = coef_stability.set_index("Feature")

    rows = []
    for feat in top_features:
        shap_row = shap_map.loc[feat]
        coef_mean = float(coef_map.loc[feat, "Coefficient"]) if feat in coef_map.index else np.nan
        abs_coef = abs(coef_mean) if np.isfinite(coef_mean) else np.nan
        stab = (
            stab_map.loc[feat, "Direction_Stability"]
            if feat in stab_map.index
            else "unknown"
        )
        rows.append(
            {
                "Feature": feat,
                "SHAP_Rank": int(shap_row["Rank"]),
                "Mean_Abs_SHAP": float(shap_row["Mean_Abs_SHAP"]),
                "Coefficient_Mean": coef_mean,
                "Abs_Coefficient_Mean": abs_coef,
                "Coefficient_Direction_Stability": stab,
            }
        )
    return pd.DataFrame(rows)


def _rank_feature(shap_global: pd.DataFrame, feature: str) -> Optional[int]:
    match = shap_global.loc[shap_global["Feature"] == feature, "Rank"]
    return int(match.iloc[0]) if not match.empty else None


def build_dx_feature_report(shap_global: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feat in DX_FEATURES:
        match = shap_global.loc[shap_global["Feature"] == feat]
        rows.append(
            {
                "Feature": feat,
                "SHAP_Rank": _rank_feature(shap_global, feat),
                "Mean_Abs_SHAP": float(match["Mean_Abs_SHAP"].iloc[0])
                if not match.empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_missingness_report(shap_global: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feat in MISSINGNESS_FEATURES:
        match = shap_global.loc[shap_global["Feature"] == feat]
        rows.append(
            {
                "Feature": feat,
                "Category": "Data availability / missingness indicators",
                "SHAP_Rank": _rank_feature(shap_global, feat),
                "Mean_Abs_SHAP": float(match["Mean_Abs_SHAP"].iloc[0])
                if not match.empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_false_negative_analysis(
    shap_records: pd.DataFrame,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Exploratory FN vs TP SHAP pattern comparison."""
    oof_key = oof_df[
        ["Original_Row_Index", "Repeat", "Fold", "Fold_ID", "True_Label", "Predicted_Class"]
    ].copy()
    merged = shap_records.merge(
        oof_key,
        on=["Original_Row_Index", "Repeat", "Fold", "Fold_ID"],
        how="inner",
    )
    tp = merged[(merged["True_Label"] == 1) & (merged["Predicted_Class"] == 1)]
    fn = merged[(merged["True_Label"] == 1) & (merged["Predicted_Class"] == 0)]

    all_features = sorted(set(merged["Feature"].unique()))
    rows = []
    for feat in all_features:
        tp_abs = tp.loc[tp["Feature"] == feat, "SHAP_Value"].abs()
        fn_abs = fn.loc[fn["Feature"] == feat, "SHAP_Value"].abs()
        tp_mean = float(tp_abs.mean()) if len(tp_abs) else np.nan
        fn_mean = float(fn_abs.mean()) if len(fn_abs) else np.nan
        rows.append(
            {
                "Feature": feat,
                "Mean_Abs_SHAP_TP": tp_mean,
                "Mean_Abs_SHAP_FN": fn_mean,
                "Difference": fn_mean - tp_mean if np.isfinite(tp_mean) and np.isfinite(fn_mean) else np.nan,
                "N_TP_Records": len(tp_abs),
                "N_FN_Records": len(fn_abs),
            }
        )
    out = pd.DataFrame(rows).sort_values(
        "Mean_Abs_SHAP_FN", ascending=False, na_position="last"
    ).reset_index(drop=True)
    return out


def _top_shap_contributors(
    shap_records: pd.DataFrame,
    row_idx: int,
    repeat: int,
    fold: int,
    fold_id: int,
    n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = (
        (shap_records["Original_Row_Index"] == row_idx)
        & (shap_records["Repeat"] == repeat)
        & (shap_records["Fold"] == fold)
        & (shap_records["Fold_ID"] == fold_id)
    )
    subset = shap_records.loc[mask, ["Feature", "SHAP_Value"]].copy()
    pos = subset[subset["SHAP_Value"] > 0].sort_values("SHAP_Value", ascending=False).head(n)
    neg = subset[subset["SHAP_Value"] < 0].sort_values("SHAP_Value").head(n)
    return pos, neg


def build_local_explanations(
    shap_records: pd.DataFrame,
    oof_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select TP, FN, FP from OOF predictions and report top SHAP contributors."""
    tp = oof_df[(oof_df["True_Label"] == 1) & (oof_df["Predicted_Class"] == 1)]
    fn = oof_df[(oof_df["True_Label"] == 1) & (oof_df["Predicted_Class"] == 0)]
    fp = oof_df[(oof_df["True_Label"] == 0) & (oof_df["Predicted_Class"] == 1)]

    samples: list[tuple[str, pd.Series]] = []
    if not tp.empty:
        samples.append(("correctly_predicted_positive", tp.iloc[0]))
    if not fn.empty:
        samples.append(("false_negative", fn.iloc[0]))
    if not fp.empty:
        samples.append(("false_positive", fp.iloc[0]))

    rows = []
    for case_type, sample in samples:
        pos, neg = _top_shap_contributors(
            shap_records,
            int(sample["Original_Row_Index"]),
            int(sample["Repeat"]),
            int(sample["Fold"]),
            int(sample["Fold_ID"]),
        )
        for _, r in pos.iterrows():
            rows.append(
                {
                    "Case_Type": case_type,
                    "Original_Row_Index": int(sample["Original_Row_Index"]),
                    "Repeat": int(sample["Repeat"]),
                    "Fold": int(sample["Fold"]),
                    "Fold_ID": int(sample["Fold_ID"]),
                    "True_Label": int(sample["True_Label"]),
                    "Predicted_Probability": float(sample["Predicted_Probability"]),
                    "Predicted_Class": int(sample["Predicted_Class"]),
                    "Contributor_Type": "positive",
                    "Feature": r["Feature"],
                    "SHAP_Value": float(r["SHAP_Value"]),
                }
            )
        for _, r in neg.iterrows():
            rows.append(
                {
                    "Case_Type": case_type,
                    "Original_Row_Index": int(sample["Original_Row_Index"]),
                    "Repeat": int(sample["Repeat"]),
                    "Fold": int(sample["Fold"]),
                    "Fold_ID": int(sample["Fold_ID"]),
                    "True_Label": int(sample["True_Label"]),
                    "Predicted_Probability": float(sample["Predicted_Probability"]),
                    "Predicted_Class": int(sample["Predicted_Class"]),
                    "Contributor_Type": "negative",
                    "Feature": r["Feature"],
                    "SHAP_Value": float(r["SHAP_Value"]),
                }
            )
    return pd.DataFrame(rows)


def _select_dependence_features(
    shap_global: pd.DataFrame,
    max_features: int = 5,
) -> list[str]:
    top = shap_global["Feature"].head(15).tolist()
    selected = []
    for feat in top:
        if feat in CONTINUOUS_DEPENDENCE_CANDIDATES:
            selected.append(feat)
        if len(selected) >= max_features:
            break
    return selected


def save_shap_beeswarm(
    shap_records: pd.DataFrame,
    shap_global: pd.DataFrame,
    path: Path,
    top_n: int = 15,
) -> None:
    top_features = shap_global.head(top_n)["Feature"].tolist()
    subset = shap_records[shap_records["Feature"].isin(top_features)].copy()
    record_keys = ["Original_Row_Index", "Repeat", "Fold", "Fold_ID"]

    pivot_shap = subset.pivot_table(
        index=record_keys,
        columns="Feature",
        values="SHAP_Value",
        aggfunc="first",
    )
    pivot_feat = subset.pivot_table(
        index=record_keys,
        columns="Feature",
        values="Feature_Value",
        aggfunc="first",
    )
    pivot_shap = pivot_shap.reindex(columns=top_features)
    pivot_feat = pivot_feat.reindex(columns=top_features)
    pivot_shap = pivot_shap.dropna(how="all")
    pivot_feat = pivot_feat.loc[pivot_shap.index]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        pivot_shap.to_numpy(),
        pivot_feat.to_numpy(),
        feature_names=top_features,
        show=False,
        max_display=top_n,
    )
    plt.title(
        "LogReg-L2 — Out-of-Fold SHAP Summary\nTarget: Biopsy\nDx Included",
        fontsize=11,
    )
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def save_shap_bar_plot(shap_global: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    top = shap_global.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["Feature"], top["Mean_Abs_SHAP"], color="#4C72B0")
    plt.xlabel("Mean |SHAP|")
    plt.title(
        "LogReg-L2 — Global Out-of-Fold SHAP Importance\nTarget: Biopsy | Dx Included",
        fontsize=11,
    )
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def save_dependence_plots(
    shap_records: pd.DataFrame,
    shap_global: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    features = _select_dependence_features(shap_global, max_features=5)
    saved = []
    for feat in features:
        sub = shap_records[shap_records["Feature"] == feat]
        if sub.empty:
            continue
        path = output_dir / f"logreg_l2_shap_dependence_{feat}.png"
        plt.figure(figsize=(7, 5))
        plt.scatter(sub["Feature_Value"], sub["SHAP_Value"], alpha=0.35, s=12)
        plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        plt.xlabel(feat)
        plt.ylabel("SHAP value (toward Biopsy=1)")
        plt.title(f"LogReg-L2 OOF SHAP Dependence — {feat}")
        plt.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(path)
    return saved


def _df_to_markdown_table(df: pd.DataFrame, max_rows: Optional[int] = None) -> str:
    table = df.head(max_rows) if max_rows else df
    if table.empty:
        return "_No data._"
    cols = list(table.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in table.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}" if np.isfinite(val) else "—")
            elif val is None or (isinstance(val, float) and np.isnan(val)):
                cells.append("—")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_explainability_report(
    shap_global: pd.DataFrame,
    coef_table: pd.DataFrame,
    coef_stability: pd.DataFrame,
    shap_vs_coef: pd.DataFrame,
    dx_report: pd.DataFrame,
    missingness_report: pd.DataFrame,
    fn_analysis: pd.DataFrame,
    local_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    config: PipelineConfig,
    paths: dict[str, Path],
    dependence_paths: list[Path],
) -> Path:
    fn_count = int(
        ((oof_df["True_Label"] == 1) & (oof_df["Predicted_Class"] == 0)).sum()
    )
    n_outer = config.cv_n_splits * config.cv_n_repeats

    sections = [
        "# LogReg-L2 Explainability Report",
        "",
        "## Model Context",
        "",
        "Target: Biopsy",
        "Scenario: Dx Included",
        "Model: LogReg-L2",
        f"Decision threshold: {DECISION_THRESHOLD:.2f}",
        "",
        "## Why This Model Was Selected",
        "",
        f"PR-AUC = {MODEL_CONTEXT['PR_AUC']:.4f}",
        f"MCC = {MODEL_CONTEXT['MCC']:.4f}",
        f"Recall = {MODEL_CONTEXT['Recall']:.4f}",
        f"Specificity = {MODEL_CONTEXT['Specificity']:.4f}",
        "",
        "Paired comparison with ExtraTrees showed no clear PR-AUC/MCC superiority,",
        "while LogReg-L2 provided higher sensitivity.",
        "",
        "## Global SHAP Importance",
        "",
        f"_Based on {n_outer} outer folds ({config.cv_n_repeats}×{config.cv_n_splits} "
        "RepeatedStratifiedKFold). Global mean |SHAP| aggregates out-of-fold validation "
        "records; the same observation may appear in multiple repeats._",
        "",
        _df_to_markdown_table(shap_global.head(15)),
        "",
        "## SHAP Direction",
        "",
        "Positive SHAP → prediction contribution toward Biopsy = 1.",
        "Negative SHAP → prediction contribution toward Biopsy = 0.",
        "",
        "> SHAP values describe model contribution, not causal effect.",
        "",
        _df_to_markdown_table(
            shap_global.head(15)[["Rank", "Feature", "Mean_SHAP", "Mean_Abs_SHAP"]]
        ),
        "",
        "## Logistic Regression Coefficients",
        "",
        "> Coefficients are not causal effects.",
        "",
        _df_to_markdown_table(
            coef_table[["Rank", "Feature", "Coefficient", "Abs_Coefficient", "Direction"]].head(15)
        ),
        "",
        "## Odds Ratios",
        "",
        "> Because continuous predictors are standardized before Logistic Regression, "
        "their odds ratios generally correspond to a one-standard-deviation increase "
        "in the transformed predictor rather than a one-unit increase in the original "
        "measurement scale. Binary features are also scaled by StandardScaler in this "
        "pipeline, so their odds ratios reflect a one-SD change in the scaled binary "
        "indicator.",
        "",
        _df_to_markdown_table(coef_table.head(15)),
        "",
        "## Coefficient Stability",
        "",
        _df_to_markdown_table(coef_stability.head(15)),
        "",
        "## Dx Feature Contribution",
        "",
        _df_to_markdown_table(dx_report),
        "",
        "## Missingness Indicator Contribution",
        "",
        _df_to_markdown_table(missingness_report),
        "",
        "## False Negative Analysis",
        "",
        f"Out-of-fold false negatives (True=1, Pred=0 at threshold={DECISION_THRESHOLD:.2f}): "
        f"**{fn_count}** validation records.",
        "",
        "_Exploratory analysis — small positive-class sample; avoid automatic clinical inference._",
        "",
        _df_to_markdown_table(fn_analysis.head(15)),
        "",
        "## Local Explanations",
        "",
        "_Model behaviour examples only — not clinical case interpretation._",
        "",
        _df_to_markdown_table(local_df),
        "",
        "## SHAP vs Coefficient Comparison",
        "",
        "_Coefficient magnitude describes the fitted linear model parameter, whereas "
        "SHAP represents contribution to predictions relative to the explainer baseline._",
        "",
        _df_to_markdown_table(shap_vs_coef),
        "",
        "## Correlated Feature Warning",
        "",
        "> Strongly correlated predictors may share or redistribute attribution. "
        "Therefore, a relatively low SHAP value does not necessarily imply that a "
        "correlated feature contains no predictive information.",
        "",
        "Observed correlations in this dataset include:",
        "- Age ↔ Sexual_activity_duration (≈ 0.95)",
        "- Smokes ↔ Smoking_status_Sigara_iciyor (≈ 1.00)",
        "- Smokes_years ↔ Smoking_years_ratio (≈ 0.95)",
        "",
        "## Interpretation Limitations",
        "",
        "- SHAP is not causal.",
        "- Coefficients are not causal effects.",
        "- Correlated features can redistribute attribution.",
        "- Small positive-class sample limits stability.",
        "- Repeated-CV explanations contain repeated validation observations across repeats.",
        "",
        "## Generated Artifacts",
        "",
    ]
    for key, path in paths.items():
        if key != "dir" and path.exists():
            sections.append(f"- `{path.name}`")
    for dep in dependence_paths:
        sections.append(f"- `{dep.name}`")

    report_path = paths["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def print_explainability_summary(
    shap_global: pd.DataFrame,
    coef_table: pd.DataFrame,
    dx_report: pd.DataFrame,
    oof_df: pd.DataFrame,
    paths: dict[str, Path],
    config: Optional[PipelineConfig] = None,
) -> None:
    fn_count = int(
        ((oof_df["True_Label"] == 1) & (oof_df["Predicted_Class"] == 0)).sum()
    )

    print("FINAL MODEL EXPLAINABILITY — LOGREG-L2")
    if config is not None:
        print(
            f"Target: Biopsy | Scenario: Dx Included | Threshold: {DECISION_THRESHOLD:.2f} | "
            f"Outer CV: {config.cv_n_splits}x{config.cv_n_repeats}"
        )
    print()
    print("Top SHAP Features")
    print(f"{'Rank':<6}{'Feature':<32}{'Mean |SHAP|':>12}")
    for _, row in shap_global.head(10).iterrows():
        print(
            f"{int(row['Rank']):<6}{row['Feature']:<32}"
            f"{row['Mean_Abs_SHAP']:>12.4f}"
        )

    pos_coef = coef_table[coef_table["Coefficient"] > 0].head(5)
    neg_coef = coef_table[coef_table["Coefficient"] < 0].head(5)

    print()
    print("Top Positive Coefficients")
    for _, row in pos_coef.iterrows():
        print(f"  {row['Feature']:<30} {row['Coefficient']:>8.4f}")

    print()
    print("Top Negative Coefficients")
    for _, row in neg_coef.iterrows():
        print(f"  {row['Feature']:<30} {row['Coefficient']:>8.4f}")

    print()
    print("Dx Feature Ranks")
    for _, row in dx_report.iterrows():
        rank = row["SHAP_Rank"]
        rank_str = str(int(rank)) if pd.notna(rank) else "—"
        shap_val = row["Mean_Abs_SHAP"]
        shap_str = f"{shap_val:.4f}" if pd.notna(shap_val) else "—"
        print(f"  {row['Feature']:<15} rank={rank_str:<4}  |SHAP|={shap_str}")

    print()
    print(f"False Negative Count (OOF records): {fn_count}")

    print()
    print("Explainability results saved:")
    for key in (
        "shap_global",
        "coefficients",
        "coefficient_stability",
        "shap_vs_coefficients",
        "local_explanations",
        "false_negative_shap",
        "beeswarm",
        "global_importance",
        "report",
    ):
        print(f"  {paths[key]}")


def save_explainability_outputs(
    raw_results: dict,
    paths: Optional[dict[str, Path]] = None,
) -> dict:
    """Aggregate, plot, persist, and return all explainability artifacts."""
    paths = paths or explainability_paths()
    paths["dir"].mkdir(parents=True, exist_ok=True)

    shap_records = raw_results["shap_records"]
    coef_fold_df = raw_results["coef_fold_df"]
    oof_df = raw_results["oof_df"]
    config = raw_results["config"]

    shap_global = aggregate_shap_global(shap_records)
    coef_table = build_coefficient_table(coef_fold_df)
    coef_stability = build_coefficient_stability(coef_fold_df)
    shap_vs_coef = build_shap_vs_coefficients(shap_global, coef_table, coef_stability)
    dx_report = build_dx_feature_report(shap_global)
    missingness_report = build_missingness_report(shap_global)
    fn_analysis = build_false_negative_analysis(shap_records, oof_df)
    local_df = build_local_explanations(shap_records, oof_df)

    shap_global.to_csv(paths["shap_global"], index=False)
    coef_table.to_csv(paths["coefficients"], index=False)
    coef_stability.to_csv(paths["coefficient_stability"], index=False)
    shap_vs_coef.to_csv(paths["shap_vs_coefficients"], index=False)
    local_df.to_csv(paths["local_explanations"], index=False)
    fn_analysis.to_csv(paths["false_negative_shap"], index=False)
    shap_records.to_csv(paths["shap_records"], index=False)

    save_shap_beeswarm(shap_records, shap_global, paths["beeswarm"])
    save_shap_bar_plot(shap_global, paths["global_importance"])
    dependence_paths = save_dependence_plots(
        shap_records, shap_global, paths["dir"]
    )

    write_explainability_report(
        shap_global=shap_global,
        coef_table=coef_table,
        coef_stability=coef_stability,
        shap_vs_coef=shap_vs_coef,
        dx_report=dx_report,
        missingness_report=missingness_report,
        fn_analysis=fn_analysis,
        local_df=local_df,
        oof_df=oof_df,
        config=config,
        paths=paths,
        dependence_paths=dependence_paths,
    )

    print_explainability_summary(
        shap_global, coef_table, dx_report, oof_df, paths, config=config
    )

    return {
        "shap_global": shap_global,
        "coef_table": coef_table,
        "coef_stability": coef_stability,
        "shap_vs_coef": shap_vs_coef,
        "dx_report": dx_report,
        "missingness_report": missingness_report,
        "fn_analysis": fn_analysis,
        "local_df": local_df,
        "oof_df": oof_df,
        "shap_records": shap_records,
        "paths": paths,
    }
