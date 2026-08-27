from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.cards import soft_fallback


def _inject_page_styles() -> None:
    st.markdown(
        """
        <style>
        .phase2-title {
            margin: 0 0 0.35rem 0;
            color: #241844;
            font-size: clamp(2rem, 3.8vw, 2.9rem);
            font-weight: 800;
            line-height: 1.05;
        }
        .phase2-strip {
            border: 1px solid rgba(114,98,249,.16);
            background: #F3F2FF;
            color: #4B3B75;
            border-radius: 16px;
            padding: 0.78rem 0.95rem;
            margin: 0 0 1.1rem 0;
            font-size: 0.91rem;
            line-height: 1.45;
        }
        .phase2-card {
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.13);
            border-radius: 20px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 1rem;
        }
        .phase2-card h4 {
            margin: 0 0 0.55rem 0;
            color: #3A2761;
            font-size: 1rem;
            font-weight: 700;
        }
        .phase2-warn {
            background: linear-gradient(145deg, #F9EEFF 0%, #FDE6F3 100%);
            border: 1px solid rgba(253,52,136,.22);
            border-radius: 16px;
            color: #5B3566;
            padding: 0.82rem 0.92rem;
            margin: 0.3rem 0 1rem 0;
        }
        .phase2-warn b {
            display: block;
            margin-bottom: 0.32rem;
            color: #4A2A66;
        }
        .comparison-table-wrap {
            overflow-x: auto;
        }
        .comparison-table {
            width: 100%;
            min-width: 910px;
            border-collapse: separate;
            border-spacing: 0;
            color: #3A2761;
            font-size: 0.85rem;
        }
        .comparison-table th {
            background: #ECEAFF;
            color: #4A3A78;
            text-align: left;
            padding: 0.56rem 0.62rem;
            font-weight: 700;
            border-bottom: 1px solid rgba(114,98,249,.16);
        }
        .comparison-table td {
            padding: 0.54rem 0.62rem;
            border-bottom: 1px solid rgba(114,98,249,.1);
        }
        .comparison-table tr:nth-child(even) td {
            background: rgba(114,98,249,.03);
        }
        .comparison-table tr.primary-row td {
            background: rgba(253,52,136,.1) !important;
            font-weight: 700;
        }
        .comparison-table tr.challenger-row td {
            background: rgba(114,98,249,.09) !important;
        }
        .comparison-table tr.warning-row td {
            background: rgba(249,238,255,.74) !important;
            color: #6D4B84;
        }
        .decision-grid {
            display: grid;
            grid-template-columns: 1.25fr 1fr;
            gap: 0.8rem;
            margin-bottom: 0.3rem;
        }
        .decision-card {
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.14);
            border-radius: 20px;
            padding: 0.92rem 1rem;
        }
        .decision-title {
            margin: 0 0 0.52rem 0;
            color: #2F1F52;
            font-size: 1.03rem;
            font-weight: 800;
        }
        .decision-card ul {
            margin: 0;
            padding-left: 1rem;
            color: #513D7E;
            line-height: 1.5;
            font-size: 0.88rem;
        }
        .decision-chip {
            display: inline-block;
            border-radius: 999px;
            border: 1px solid rgba(114,98,249,.2);
            background: #F3F2FF;
            color: #4A3A78;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.24rem 0.58rem;
            margin-right: 0.35rem;
            margin-bottom: 0.3rem;
        }
        .decision-foot {
            margin-top: 0.45rem;
            color: #6E5A96;
            font-size: 0.82rem;
            font-weight: 600;
        }
        @media (max-width: 980px) {
            .decision-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_pr_auc_ranking(df: pd.DataFrame) -> go.Figure:
    frame = df.sort_values("PR_AUC_Mean", ascending=True).copy()
    color_map = {
        "LogReg-L2": "#FD3488",
        "ExtraTrees": "#7262F9",
    }
    frame["bar_color"] = frame["Model"].map(color_map).fillna("#AC95DA")

    fig = go.Figure(
        go.Bar(
            x=frame["PR_AUC_Mean"],
            y=frame["Model"],
            orientation="h",
            marker={"color": frame["bar_color"], "line": {"color": "#FFFFFF", "width": 0.6}},
            error_x={"type": "data", "array": frame["PR_AUC_Std"], "color": "#8F7ABC", "thickness": 1},
            text=[f"{value:.4f}" for value in frame["PR_AUC_Mean"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>PR-AUC: %{x:.4f}<br>Std: %{error_x.array:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        margin={"l": 10, "r": 30, "t": 10, "b": 20},
        xaxis_title="PR-AUC (mean)",
        yaxis_title="",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        legend={"orientation": "h", "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)", zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig


def _build_tradeoff_scatter(df: pd.DataFrame) -> go.Figure:
    finalists = {"LogReg-L2", "ExtraTrees", "Stacking"}
    fig = go.Figure()

    for _, row in df.iterrows():
        model = str(row["Model"])
        is_finalist = model in finalists
        is_knn = model == "kNN"
        marker_color = "#FD3488" if model == "LogReg-L2" else "#7262F9" if model in {"ExtraTrees", "Stacking"} else "#AC95DA"
        marker_size = 15 if is_finalist else 13 if is_knn else 10
        marker_symbol = "diamond" if is_finalist else "circle"
        label = model if is_finalist or is_knn else ""

        fig.add_trace(
            go.Scatter(
                x=[row["Recall_Mean"]],
                y=[row["Specificity_Mean"]],
                mode="markers+text" if label else "markers",
                text=[label] if label else None,
                textposition="top center",
                marker={
                    "size": marker_size,
                    "color": marker_color,
                    "symbol": marker_symbol,
                    "line": {"color": "#FFFFFF", "width": 1.2},
                    "opacity": 0.95 if is_finalist or is_knn else 0.72,
                },
                name=model,
                showlegend=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "PR-AUC: %{customdata[1]:.4f}<br>"
                    "MCC: %{customdata[2]:.4f}<br>"
                    "Recall: %{x:.4f}<br>"
                    "Specificity: %{y:.4f}<br>"
                    "Precision: %{customdata[3]:.4f}<extra></extra>"
                ),
                customdata=[
                    [
                        model,
                        row["PR_AUC_Mean"],
                        row["MCC_Mean"],
                        row["Precision_Mean"],
                    ]
                ],
            )
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        margin={"l": 10, "r": 15, "t": 10, "b": 20},
        xaxis_title="Recall",
        yaxis_title="Specificity",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        legend={"orientation": "h", "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)", range=[0, 1.02])
    fig.update_yaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)", range=[0, 1.02])
    return fig


def _render_table(df: pd.DataFrame) -> None:
    frame = (
        df[
            [
                "Model",
                "PR_AUC_Mean",
                "PR_AUC_Std",
                "ROC_AUC_Mean",
                "MCC_Mean",
                "Precision_Mean",
                "Recall_Mean",
                "Specificity_Mean",
                "F1_Mean",
            ]
        ]
        .sort_values("PR_AUC_Mean", ascending=False)
        .copy()
    )
    frame.columns = ["Model", "PR-AUC", "Std", "ROC-AUC", "MCC", "Precision", "Recall", "Specificity", "F1"]
    for col in frame.columns[1:]:
        frame[col] = frame[col].map(lambda value: f"{float(value):.4f}")

    rows_html = []
    for _, row in frame.iterrows():
        model = row["Model"]
        css_class = "primary-row" if model == "LogReg-L2" else "challenger-row" if model == "ExtraTrees" else "warning-row" if model == "kNN" else ""
        tds = "".join(f"<td>{row[col]}</td>" for col in frame.columns)
        rows_html.append(f'<tr class="{css_class}">{tds}</tr>')

    table_html = f"""
    <div class="phase2-card">
        <h4>Model Karşılaştırma Tablosu</h4>
        <div class="comparison-table-wrap">
            <table class="comparison-table">
                <thead><tr>{"".join(f"<th>{col}</th>" for col in frame.columns)}</tr></thead>
                <tbody>{"".join(rows_html)}</tbody>
            </table>
        </div>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def _metric_or_na(row: pd.Series | None, metric: str) -> str:
    if row is None:
        return "N/A"
    value = row.get(metric)
    return "N/A" if pd.isna(value) else f"{float(value):.4f}"


def render(context: dict) -> None:
    _inject_page_styles()
    df = context["benchmark_df"]
    snapshot = context.get("dataset_snapshot", {})
    ratio = float(snapshot.get("positive_ratio", 55 / 856))

    st.markdown('<h1 class="phase2-title">Model Karşılaştırması</h1>', unsafe_allow_html=True)
    st.markdown(
        (
            '<div class="phase2-strip">'
            "13 model, 5×5 tekrarlı tabakalı çapraz doğrulama ile karşılaştırıldı.<br>"
            "Ana seçim metriği PR-AUC'dir."
            f"<br>Biopsy positive ratio: {ratio:.4f} (55 / 856)"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    if df.empty:
        soft_fallback("Output unavailable: benchmark CSV bulunamadı.")
        return

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="phase2-card"><h4>PR-AUC Ranking</h4>', unsafe_allow_html=True)
        st.plotly_chart(
            _build_pr_auc_ranking(df),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="phase2-card"><h4>Performance Trade-Off (Recall vs Specificity)</h4>', unsafe_allow_html=True)
        st.plotly_chart(
            _build_tradeoff_scatter(df),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="phase2-warn">
            <b>Yüksek PR-AUC tek başına yeterli değildir.</b>
            kNN benchmarkta yüksek PR-AUC üretmiştir (0.2116), ancak Recall yaklaşık 0.0327'dir.
            Bu nedenle pozitif vakaların büyük bölümünü kaçırdığı için finalist olarak seçilmemiştir.
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_table(df)

    extra_row = df.loc[df["Model"] == "ExtraTrees"]
    extra = extra_row.iloc[0] if not extra_row.empty else None
    st.markdown(
        f"""
        <div class="decision-grid">
            <div class="decision-card">
                <p class="decision-title">Neden LogReg-L2?</p>
                <ul>
                    <li>ExtraTrees ile PR-AUC ve MCC açısından açık üstünlük yok.</li>
                    <li>LogReg-L2 Recall daha yüksek.</li>
                    <li>Logistic Regression daha kolay yorumlanabilir.</li>
                    <li>SHAP + coefficient analysis yapılabilir.</li>
                    <li>Primary candidate olarak korundu.</li>
                </ul>
            </div>
            <div class="decision-card">
                <p class="decision-title">Challenger</p>
                <div class="decision-chip">ExtraTrees</div><br/>
                <div class="decision-chip">PR-AUC {_metric_or_na(extra, "PR_AUC_Mean")}</div>
                <div class="decision-chip">MCC {_metric_or_na(extra, "MCC_Mean")}</div>
                <div class="decision-chip">Recall {_metric_or_na(extra, "Recall_Mean")}</div>
                <div class="decision-chip">Specificity {_metric_or_na(extra, "Specificity_Mean")}</div>
                <div class="decision-foot">Secondary / challenger model</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
