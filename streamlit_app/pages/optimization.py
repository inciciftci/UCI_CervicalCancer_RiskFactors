from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.constants import CIKTILAR_DIR

METRICS_ORDER = ["PR_AUC", "MCC", "Recall", "Specificity", "Precision", "F1", "ROC_AUC"]
METRIC_LABELS = {
    "PR_AUC": "PR-AUC",
    "MCC": "MCC",
    "Recall": "Recall",
    "Specificity": "Specificity",
    "Precision": "Precision",
    "F1": "F1",
    "ROC_AUC": "ROC-AUC",
}


def _inject_page_styles() -> None:
    st.markdown(
        """
        <style>
        .opt-title {
            margin: 0;
            color: var(--deep-purple);
            font-size: clamp(2rem, 4.2vw, 2.8rem);
            font-weight: 800;
            line-height: 1.06;
        }
        .opt-subtitle {
            margin: 0.35rem 0 0.75rem 0;
            color: var(--secondary-purple);
            font-size: 0.92rem;
            font-weight: 600;
        }
        .opt-strip {
            border: 1px solid var(--border);
            border-radius: 16px;
            background: var(--soft-surface);
            color: var(--text-purple);
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.7rem;
            font-size: 0.88rem;
        }
        .opt-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 1rem;
        }
        .opt-badge {
            border-radius: 999px;
            border: 1px solid var(--border);
            background: var(--surface);
            color: var(--text-purple);
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.22rem 0.6rem;
        }
        .opt-hero {
            background: linear-gradient(140deg, #261948 0%, #392862 60%, #4b347a 100%);
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 24px;
            padding: 1rem;
            color: #fff;
            margin-bottom: 1rem;
        }
        .opt-hero-grid {
            display: grid;
            grid-template-columns: 1.2fr 1fr;
            gap: 0.75rem;
            align-items: center;
        }
        .opt-overline {
            color: #d7cbff;
            text-transform: uppercase;
            letter-spacing: .08em;
            font-size: 0.73rem;
            margin-bottom: 0.25rem;
        }
        .opt-headline {
            margin: 0;
            font-size: 1.42rem;
            font-weight: 800;
        }
        .opt-meta {
            margin-top: 0.45rem;
            color: #f0e7ff;
            font-size: 0.82rem;
            line-height: 1.6;
        }
        .opt-kpi {
            text-align: center;
            border: 1px solid rgba(255,255,255,.18);
            border-radius: 16px;
            padding: 0.65rem 0.6rem;
            background: rgba(255,255,255,.09);
        }
        .opt-kpi .k {
            color: #ded1ff;
            font-size: 0.75rem;
            letter-spacing: .05em;
            text-transform: uppercase;
        }
        .opt-kpi .v {
            margin-top: 0.2rem;
            font-size: 2rem;
            font-weight: 800;
            line-height: 1;
        }
        .opt-secondary {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.45rem;
            margin-top: 0.65rem;
        }
        .opt-secondary-item {
            border: 1px solid rgba(255,255,255,.15);
            border-radius: 12px;
            background: rgba(255,255,255,.08);
            padding: 0.45rem;
            text-align: center;
        }
        .opt-secondary-item span {
            display: block;
            color: #d9cdff;
            font-size: 0.72rem;
            margin-bottom: 0.15rem;
        }
        .opt-secondary-item b {
            font-size: 0.98rem;
        }
        .opt-hero-note {
            margin-top: 0.65rem;
            color: #dfd3ff;
            font-size: 0.8rem;
        }
        .opt-section-title {
            margin: 1rem 0 0.2rem 0;
            color: var(--deep-purple);
            font-size: 1.22rem;
            font-weight: 800;
        }
        .opt-section-sub {
            color: var(--secondary-purple);
            font-size: 0.84rem;
            margin-bottom: 0.65rem;
        }
        .opt-card {
            border: 1px solid var(--border);
            border-radius: 18px;
            background: var(--surface);
            padding: 0.85rem 0.9rem;
            margin-bottom: 0.75rem;
        }
        .opt-card h4 {
            margin: 0 0 0.4rem 0;
            color: var(--text-purple);
            font-size: 0.98rem;
        }
        .opt-method-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.45rem;
        }
        .opt-method-item {
            border: 1px solid var(--border);
            border-radius: 13px;
            background: var(--soft-surface);
            padding: 0.45rem 0.5rem;
        }
        .opt-method-item span {
            display: block;
            color: var(--muted-purple);
            font-size: 0.69rem;
            margin-bottom: 0.1rem;
        }
        .opt-method-item b {
            color: var(--text-purple);
            font-size: 0.82rem;
        }
        .opt-vs-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.7rem;
        }
        .opt-vs-model {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: var(--surface);
            padding: 0.55rem 0.62rem;
        }
        .opt-vs-head {
            margin-bottom: 0.35rem;
            color: var(--deep-purple);
            font-size: 0.86rem;
            font-weight: 800;
        }
        .opt-row {
            display: flex;
            justify-content: space-between;
            border-top: 1px solid rgba(114,98,249,.08);
            padding: 0.3rem 0;
            color: var(--text-purple);
            font-size: 0.81rem;
        }
        .opt-row:first-of-type {
            border-top: none;
        }
        .opt-delta-neg {
            color: #C13F7B;
            font-weight: 700;
        }
        .opt-delta-pos {
            color: #4F3F9D;
            font-weight: 700;
        }
        .opt-delta-zero {
            color: var(--muted-purple);
            font-weight: 700;
        }
        .opt-pr-highlight {
            border: 1px solid rgba(253,52,136,.25);
            background: rgba(253,52,136,.08);
            border-radius: 10px;
            padding: 0.33rem 0.4rem;
        }
        .opt-verdict-bad {
            border: 1px solid rgba(253,52,136,.28);
            border-radius: 16px;
            background: linear-gradient(145deg, #F9EEFF 0%, #FDE6F3 100%);
            color: #5C3466;
            padding: 0.85rem 0.92rem;
            margin-top: 0.1rem;
        }
        .opt-verdict-bad b {
            display: block;
            color: #4A2A66;
            font-size: 1rem;
            margin-bottom: 0.22rem;
        }
        .opt-flow {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            align-items: center;
        }
        .opt-flow-step {
            border: 1px solid var(--border);
            border-radius: 11px;
            background: var(--soft-surface);
            color: var(--text-purple);
            font-size: 0.77rem;
            font-weight: 700;
            padding: 0.35rem 0.52rem;
        }
        .opt-flow-arrow {
            color: var(--secondary-purple);
            font-size: 0.82rem;
            font-weight: 800;
        }
        .opt-final-hero {
            border: 1px solid rgba(114,98,249,.18);
            border-radius: 22px;
            background: linear-gradient(145deg, #241844 0%, #34245C 65%, #4A347D 100%);
            color: #fff;
            padding: 1rem;
            margin-top: 0.35rem;
        }
        .opt-final-hero h3 {
            margin: 0 0 0.32rem 0;
            font-size: 1.26rem;
        }
        .opt-retain {
            margin: 0.25rem 0 0.55rem 0;
            font-size: 1.7rem;
            font-weight: 800;
            line-height: 1.02;
        }
        .opt-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.36rem;
            margin-bottom: 0.55rem;
        }
        .opt-chip {
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,.2);
            background: rgba(255,255,255,.1);
            color: #f3ebff;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.22rem 0.55rem;
        }
        .opt-final-copy {
            color: #ded1ff;
            font-size: 0.83rem;
        }
        .opt-asset-caption {
            margin-top: 0.38rem;
            color: var(--secondary-purple);
            font-size: 0.79rem;
        }
        @media (max-width: 980px) {
            .opt-hero-grid, .opt-vs-grid {
                grid-template-columns: 1fr;
            }
            .opt-method-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _resolve_asset(relative_path: str) -> Path | None:
    path = CIKTILAR_DIR / relative_path
    return path if path.exists() else None


def _plotly_base(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        margin={"l": 10, "r": 12, "t": 16, "b": 20},
        legend={"orientation": "h", "y": 1.08, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(58,39,97,0.08)")
    return fig


def _model_row_map(df: pd.DataFrame, key_col: str) -> dict[str, pd.Series]:
    data: dict[str, pd.Series] = {}
    if df.empty or key_col not in df.columns:
        return data
    for _, row in df.iterrows():
        data[str(row[key_col]).strip()] = row
    return data


def _format_delta(value: float, *, percent: bool = False) -> tuple[str, str]:
    if percent:
        text = f"{value * 100:+.2f}%"
    else:
        text = f"{value:+.4f}"
    if value > 0:
        return text, "opt-delta-pos"
    if value < 0:
        return text, "opt-delta-neg"
    return text.replace("+", ""), "opt-delta-zero"


def _render_metric_rows(
    left_name: str,
    right_name: str,
    left_vals: dict[str, float],
    right_vals: dict[str, float],
    deltas: dict[str, float],
) -> None:
    left_rows = []
    right_rows = []
    for metric in METRICS_ORDER:
        is_recall_spec = metric in {"Recall", "Specificity"}
        left_value = f"{left_vals.get(metric, np.nan):.4f}" if not is_recall_spec else f"{left_vals.get(metric, np.nan) * 100:.2f}%"
        right_value = f"{right_vals.get(metric, np.nan):.4f}" if not is_recall_spec else f"{right_vals.get(metric, np.nan) * 100:.2f}%"
        delta_text, delta_cls = _format_delta(deltas.get(metric, 0.0))
        row_class = "opt-pr-highlight" if metric == "PR_AUC" else ""
        left_rows.append(
            f'<div class="opt-row {row_class}"><span>{METRIC_LABELS[metric]}</span><b>{left_value}</b></div>'
        )
        right_rows.append(
            f'<div class="opt-row {row_class}"><span>{METRIC_LABELS[metric]}</span><b>{right_value}</b><span class="{delta_cls}">{delta_text}</span></div>'
        )

    st.markdown(
        f"""
        <div class="opt-vs-grid">
            <div class="opt-vs-model">
                <div class="opt-vs-head">{left_name}</div>
                {"".join(left_rows)}
            </div>
            <div class="opt-vs-model">
                <div class="opt-vs-head">{right_name} (delta)</div>
                {"".join(right_rows)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_timeline() -> None:
    steps = [
        "13-model benchmark",
        "Finalists",
        "Paired LogReg vs ExtraTrees",
        "LogReg primary",
        "SHAP",
        "Nested Optuna",
        "FLAML",
        "Final configuration retained",
    ]
    chunks: list[str] = []
    for idx, step in enumerate(steps):
        chunks.append(f'<span class="opt-flow-step">{step}</span>')
        if idx < len(steps) - 1:
            chunks.append('<span class="opt-flow-arrow">→</span>')
    st.markdown(
        f"""
        <div class="opt-card">
            <h4>Final Experiment Timeline</h4>
            <div class="opt-flow">{"".join(chunks)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(context: dict) -> None:
    _inject_page_styles()

    optuna_cmp = context["optuna_comparison_df"]
    optuna_folds = context["optuna_outer_folds_df"]
    flaml_cmp = context["flaml_vs_logreg_df"]
    flaml_paired = context["flaml_paired_df"]
    flaml_freq = context["flaml_freq_df"]

    st.markdown('<h1 class="opt-title">Model Optimizasyonu</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="opt-subtitle">Targeted Hyperparameter Optimization + AutoML Challenger</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="opt-strip">Her iki deneyde de asıl başarı kriteri unseen outer-fold PR-AUC performansıdır.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="opt-badges">
            <span class="opt-badge">Nested CV</span>
            <span class="opt-badge">PR-AUC primary</span>
            <span class="opt-badge">Threshold 0.50 fixed</span>
            <span class="opt-badge">No SMOTE</span>
            <span class="opt-badge">Leakage-safe</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="opt-hero">
            <div class="opt-hero-grid">
                <div>
                    <div class="opt-overline">Current Primary Configuration</div>
                    <p class="opt-headline">LogReg-L2</p>
                    <div class="opt-meta">
                        C: <b>0.01</b><br/>
                        Scenario: <b>Dx Included</b><br/>
                        Threshold: <b>0.50</b>
                    </div>
                </div>
                <div class="opt-kpi">
                    <div class="k">PR-AUC</div>
                    <div class="v">0.1840</div>
                </div>
            </div>
            <div class="opt-secondary">
                <div class="opt-secondary-item"><span>MCC</span><b>0.1705</b></div>
                <div class="opt-secondary-item"><span>Recall</span><b>45.82%</b></div>
                <div class="opt-secondary-item"><span>Specificity</span><b>81.80%</b></div>
            </div>
            <div class="opt-hero-note">This configuration remained the primary candidate after optimization experiments.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if optuna_cmp.empty or flaml_cmp.empty:
        soft_fallback("Output unavailable: optimization kaynak dosyaları eksik.")
        return

    st.markdown('<h3 class="opt-section-title">Optuna — Nested Hyperparameter Optimization</h3>', unsafe_allow_html=True)
    st.markdown(
        '<div class="opt-section-sub">LogReg-L2 regularization strength C optimized inside nested CV.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="opt-card">
            <div class="opt-method-grid">
                <div class="opt-method-item"><span>Outer CV</span><b>5×5</b></div>
                <div class="opt-method-item"><span>Inner CV</span><b>5-fold</b></div>
                <div class="opt-method-item"><span>Trials / outer fold</span><b>50</b></div>
                <div class="opt-method-item"><span>Objective</span><b>PR-AUC</b></div>
                <div class="opt-method-item"><span>Search</span><b>C ∈ [1e-4, 1e3] log-scale</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_rows = _model_row_map(optuna_cmp, "Metric")
    left_vals = {m: float(metric_rows[m]["Untuned_Mean"]) for m in METRICS_ORDER if m in metric_rows}
    right_vals = {m: float(metric_rows[m]["Tuned_Mean"]) for m in METRICS_ORDER if m in metric_rows}
    deltas = {m: float(metric_rows[m]["Mean_Delta"]) for m in METRICS_ORDER if m in metric_rows}
    st.markdown('<div class="opt-card"><h4>Untuned vs Optuna Tuned</h4>', unsafe_allow_html=True)
    _render_metric_rows("Untuned", "Optuna Tuned", left_vals, right_vals, deltas)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="opt-verdict-bad">
            <b>Optuna Verdict · PERFORMANCE DECREASE</b>
            Threshold-dependent metriklerin bir bolumu iyilesmis olsa da primary metric olan outer-CV PR-AUC 0.1840'dan 0.1758'e dustu.
            <div style="margin-top:.35rem;font-weight:700;">Therefore the tuned configuration was not retained.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_c_median = float(optuna_folds["Best_C"].median()) if not optuna_folds.empty and "Best_C" in optuna_folds.columns else 0.0
    best_c_min = float(optuna_folds["Best_C"].min()) if not optuna_folds.empty and "Best_C" in optuna_folds.columns else 0.0
    best_c_max = float(optuna_folds["Best_C"].max()) if not optuna_folds.empty and "Best_C" in optuna_folds.columns else 0.0
    geo_mean = float(np.exp(np.mean(np.log(optuna_folds["Best_C"])))) if not optuna_folds.empty and "Best_C" in optuna_folds.columns else 0.0

    c_col, t_col = st.columns(2, gap="large")
    with c_col:
        st.markdown(
            f"""
            <div class="opt-card">
                <h4>Selected Regularization Strength</h4>
                <div class="opt-row"><span>Untuned C</span><b>0.01</b></div>
                <div class="opt-row"><span>Best C median</span><b>{best_c_median:.6f}</b></div>
                <div class="opt-row"><span>Geometric mean</span><b>{geo_mean:.6f}</b></div>
                <div class="opt-row"><span>Range</span><b>{best_c_min:.6f} - {best_c_max:.6f}</b></div>
                <div class="opt-asset-caption">Optuna generally favored stronger L2 regularization, but selected C showed substantial fold-to-fold variability.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        best_c_asset = _resolve_asset("optuna_logreg/optuna_logreg_best_c_dagilimi.png")
        if best_c_asset is not None:
            st.image(str(best_c_asset), caption="Best C distribution", use_container_width=True)
    with t_col:
        st.markdown(
            """
            <div class="opt-card">
                <h4>Trial History Insight</h4>
                <div class="opt-asset-caption">Inner-CV improvement did not translate to outer-CV PR-AUC improvement.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        trial_asset = _resolve_asset("optuna_logreg/optuna_logreg_trial_gecmisi.png")
        if trial_asset is not None:
            st.image(str(trial_asset), caption="Optuna trial history", use_container_width=True)

    st.markdown(
        """
        <div class="opt-card">
            <h4>Why Nested CV?</h4>
            <div class="opt-flow">
                <span class="opt-flow-step">Outer Train</span>
                <span class="opt-flow-arrow">↓</span>
                <span class="opt-flow-step">Inner CV</span>
                <span class="opt-flow-arrow">↓</span>
                <span class="opt-flow-step">Optuna search</span>
                <span class="opt-flow-arrow">↓</span>
                <span class="opt-flow-step">Best C</span>
                <span class="opt-flow-arrow">↓</span>
                <span class="opt-flow-step">Outer Validation</span>
            </div>
            <div class="opt-asset-caption">Outer validation was never used to select hyperparameters.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<h3 class="opt-section-title">FLAML — AutoML Challenger</h3>', unsafe_allow_html=True)
    st.markdown(
        '<div class="opt-section-sub">Automated estimator + hyperparameter search</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="opt-card">
            <div class="opt-method-grid">
                <div class="opt-method-item"><span>Outer CV</span><b>5×5</b></div>
                <div class="opt-method-item"><span>Internal CV</span><b>5-fold</b></div>
                <div class="opt-method-item"><span>Time budget</span><b>300 sec / outer fold</b></div>
                <div class="opt-method-item"><span>Estimator space</span><b>extra_tree · rf · lgbm · xgboost</b></div>
                <div class="opt-method-item"><span>Primary objective</span><b>PR-AUC</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flaml_rows = _model_row_map(flaml_cmp, "Model")
    logreg_row = flaml_rows.get("Untuned LogReg-L2")
    flaml_row = flaml_rows.get("FLAML Challenger")
    if logreg_row is None or flaml_row is None:
        soft_fallback("Output unavailable: FLAML satirlari eksik.")
        return

    left_flaml = {m: float(logreg_row[m]) for m in METRICS_ORDER}
    right_flaml = {m: float(flaml_row[m]) for m in METRICS_ORDER}
    paired_rows = _model_row_map(flaml_paired, "Metric")
    flaml_delta = {m: float(paired_rows[m]["Mean_Delta"]) for m in METRICS_ORDER if m in paired_rows}
    st.markdown('<div class="opt-card"><h4>LogReg-L2 vs FLAML</h4>', unsafe_allow_html=True)
    _render_metric_rows("LogReg-L2", "FLAML", left_flaml, right_flaml, flaml_delta)
    st.markdown(
        '<div class="opt-asset-caption">Specificity artisi gorulse de pozitif sinif performansi (PR-AUC, Recall, F1) belirgin bicimde dustu.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    f1, f2 = st.columns(2, gap="large")
    with f1:
        st.markdown('<div class="opt-card"><h4>AutoML Model Selection</h4>', unsafe_allow_html=True)
        if not flaml_freq.empty:
            rows = []
            for _, row in flaml_freq.iterrows():
                est = str(row["Estimator"])
                n_selected = int(row["N_Selected"])
                rate = float(row["Selection_Rate"]) * 100
                rows.append(
                    f'<div class="opt-row"><span>{est}</span><b>{n_selected} / 25 ({rate:.0f}%)</b></div>'
                )
            st.markdown("".join(rows), unsafe_allow_html=True)
            st.markdown(
                '<div class="opt-asset-caption">No estimator family dominated the 25 outer folds. ExtraTrees alone: 8 / 25 (~32%).</div>',
                unsafe_allow_html=True,
            )
        freq_asset = _resolve_asset("flaml/flaml_model_secim_sikligi.png")
        if freq_asset is not None:
            st.image(str(freq_asset), caption="Model selection frequency", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="opt-card"><h4>PR-AUC Paired Wins</h4>', unsafe_allow_html=True)
        pr_auc_row = paired_rows.get("PR_AUC")
        if pr_auc_row is not None:
            logreg_wins = int(pr_auc_row["LogReg_Wins"])
            flaml_wins = int(pr_auc_row["FLAML_Wins"])
            ties = int(pr_auc_row["Ties"])
            bar_fig = go.Figure(
                [
                    go.Bar(
                        x=[logreg_wins],
                        y=["LogReg"],
                        orientation="h",
                        marker={"color": "#7262F9"},
                        name="LogReg",
                        text=[str(logreg_wins)],
                        textposition="inside",
                    ),
                    go.Bar(
                        x=[flaml_wins],
                        y=["FLAML"],
                        orientation="h",
                        marker={"color": "#FD3488"},
                        name="FLAML",
                        text=[str(flaml_wins)],
                        textposition="inside",
                    ),
                ]
            )
            bar_fig.update_layout(showlegend=False, xaxis_title="Win count")
            st.plotly_chart(_plotly_base(bar_fig), use_container_width=True, config={"displayModeBar": False})
            st.markdown(
                f'<div class="opt-asset-caption">LogReg-L2 achieved higher PR-AUC in {logreg_wins} of 25 outer folds. Ties: {ties}.</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="opt-verdict-bad">
            <b>FLAML Verdict · PERFORMANCE DECREASE</b>
            AutoML challenger did not outperform the manually selected LogReg-L2 configuration on outer-CV PR-AUC.
            <div style="margin-top:.35rem;font-weight:700;">FLAML was not retained.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="opt-final-hero">
            <h3>Final Optimization Decision</h3>
            <div class="opt-retain">RETAIN<br/>LogReg-L2<br/>C = 0.01</div>
            <div class="opt-chips">
                <span class="opt-chip">✓ Best baseline PR-AUC</span>
                <span class="opt-chip">✓ Optuna did not improve PR-AUC</span>
                <span class="opt-chip">✓ FLAML did not improve PR-AUC</span>
                <span class="opt-chip">✓ Higher Recall than main challenger</span>
                <span class="opt-chip">✓ Strong interpretability</span>
                <span class="opt-chip">✓ SHAP completed</span>
            </div>
            <div class="opt-final-copy">Neither targeted HPO nor AutoML improved the predefined primary metric. The original LogReg-L2 configuration was therefore retained.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_timeline()
