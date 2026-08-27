from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.constants import CIKTILAR_DIR, RESULTS_DIR


def _inject_page_styles() -> None:
    st.markdown(
        """
        <style>
        .ex-title {
            margin: 0 0 0.3rem 0;
            color: #241844;
            font-size: clamp(2rem, 3.8vw, 2.85rem);
            font-weight: 800;
            line-height: 1.05;
        }
        .ex-subtitle {
            margin: 0 0 0.62rem 0;
            color: #6A56A0;
            font-size: 0.95rem;
            font-weight: 600;
        }
        .ex-strip {
            border: 1px solid rgba(114,98,249,.16);
            background: #F3F2FF;
            color: #4B3B75;
            border-radius: 16px;
            padding: 0.76rem 0.95rem;
            margin: 0 0 1.05rem 0;
            font-size: 0.9rem;
            line-height: 1.45;
        }
        .ex-card {
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.13);
            border-radius: 20px;
            padding: 0.85rem 0.92rem;
            margin-bottom: 1rem;
        }
        .ex-card h4 {
            margin: 0 0 0.46rem 0;
            color: #3A2761;
            font-size: 1rem;
            font-weight: 700;
        }
        .ex-card p {
            color: #5B4A85;
            font-size: 0.87rem;
            margin: 0.3rem 0 0 0;
            line-height: 1.45;
        }
        .ex-key ul {
            margin: 0;
            padding-left: 1rem;
            color: #513D7E;
            line-height: 1.52;
            font-size: 0.88rem;
        }
        .ex-warning {
            background: linear-gradient(145deg, #F9EEFF 0%, #FDE6F3 100%);
            border: 1px solid rgba(253,52,136,.22);
            border-radius: 16px;
            color: #5B3566;
            padding: 0.82rem 0.92rem;
            margin: 0.2rem 0 1rem 0;
        }
        .ex-warning b {
            display: block;
            margin-bottom: 0.3rem;
            color: #4A2A66;
        }
        .ex-table-wrap {
            overflow-x: auto;
        }
        .ex-table {
            width: 100%;
            min-width: 900px;
            border-collapse: separate;
            border-spacing: 0;
            color: #3A2761;
            font-size: 0.84rem;
        }
        .ex-table th {
            background: #ECEAFF;
            color: #4A3A78;
            text-align: left;
            padding: 0.52rem 0.6rem;
            font-weight: 700;
            border-bottom: 1px solid rgba(114,98,249,.16);
        }
        .ex-table td {
            padding: 0.5rem 0.6rem;
            border-bottom: 1px solid rgba(114,98,249,.1);
        }
        .ex-table tr:nth-child(even) td {
            background: rgba(114,98,249,.03);
        }
        .status-badge {
            display: inline-block;
            border-radius: 999px;
            padding: 0.18rem 0.52rem;
            font-size: 0.73rem;
            font-weight: 700;
            border: 1px solid transparent;
        }
        .stable-positive { background: rgba(253,52,136,.12); color: #A62569; border-color: rgba(253,52,136,.18); }
        .stable-negative { background: rgba(114,98,249,.12); color: #4D3AA3; border-color: rgba(114,98,249,.2); }
        .mixed { background: rgba(172,149,218,.2); color: #5E4887; border-color: rgba(172,149,218,.3); }
        .direction-unstable { background: rgba(245,195,90,.2); color: #835F06; border-color: rgba(245,195,90,.3); }
        .dx-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin: 0.25rem 0 0.2rem 0;
        }
        .dx-chip {
            border-radius: 999px;
            border: 1px solid rgba(114,98,249,.2);
            background: #F3F2FF;
            color: #4A3A78;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.24rem 0.56rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _resolve_asset(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _get_shap_assets() -> tuple[Path | None, Path | None]:
    global_candidates = [
        RESULTS_DIR / "explainability" / "logreg_l2_shap_global_importance.png",
        CIKTILAR_DIR / "shap" / "logreg_shap_global_importance.png",
    ]
    beeswarm_candidates = [
        RESULTS_DIR / "explainability" / "logreg_l2_shap_beeswarm.png",
        CIKTILAR_DIR / "shap" / "logreg_shap_beeswarm.png",
    ]
    return _resolve_asset(global_candidates), _resolve_asset(beeswarm_candidates)


def _fallback_shap_chart(shap_global: pd.DataFrame) -> go.Figure:
    top10 = shap_global.head(10).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top10["Mean_Abs_SHAP"],
            y=top10["Feature"],
            orientation="h",
            marker={"color": "#AC95DA", "line": {"color": "#FFFFFF", "width": 0.6}},
            text=[f"{value:.4f}" for value in top10["Mean_Abs_SHAP"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        margin={"l": 5, "r": 25, "t": 10, "b": 20},
        xaxis_title="Mean |SHAP|",
        yaxis_title="",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        legend={"orientation": "h", "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)")
    fig.update_yaxes(showgrid=False)
    return fig


def _coefficient_chart(frame: pd.DataFrame, color: str, x_title: str) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=frame["Coefficient"].abs(),
            y=frame["Feature"],
            orientation="h",
            marker={"color": color},
            text=[f"{value:+.4f}" for value in frame["Coefficient"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Coefficient: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        margin={"l": 10, "r": 15, "t": 8, "b": 20},
        xaxis_title=x_title,
        yaxis_title="",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        legend={"orientation": "h", "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)")
    fig.update_yaxes(showgrid=False)
    return fig


def _stability_badge(value: str) -> tuple[str, str]:
    normalized = value.strip().lower()
    if normalized == "stable positive":
        return "stable positive", "stable-positive"
    if normalized == "stable negative":
        return "stable negative", "stable-negative"
    if normalized == "direction unstable":
        return "direction unstable", "direction-unstable"
    return "mixed", "mixed"


def _render_stability_table(stability_df: pd.DataFrame, shap_global: pd.DataFrame) -> None:
    required_cols = {
        "Feature",
        "Coefficient_Mean",
        "Coefficient_Std",
        "Positive_Fold_Rate",
        "Negative_Fold_Rate",
        "Direction_Stability",
    }
    if not required_cols.issubset(set(stability_df.columns)):
        soft_fallback("Explainability output unavailable")
        return

    top_shap = shap_global["Feature"].head(10).tolist()
    focus_features = set(
        top_shap
        + ["Dx_HPV", "Dx_Cancer", "Dx", "Dx_CIN", "Smokes", "Smoking_status_Sigara_iciyor", "Smokes_years", "Smoking_years_ratio"]
    )
    view = stability_df[stability_df["Feature"].isin(focus_features)].copy()
    if view.empty:
        soft_fallback("Explainability output unavailable")
        return

    view = view.sort_values(["Direction_Stability", "Coefficient_Std", "Feature"], ascending=[True, False, True]).head(18)
    rows_html = []
    for _, row in view.iterrows():
        label, badge_cls = _stability_badge(str(row["Direction_Stability"]))
        rows_html.append(
            "<tr>"
            f"<td>{row['Feature']}</td>"
            f"<td>{float(row['Coefficient_Mean']):+.4f}</td>"
            f"<td>{float(row['Coefficient_Std']):.4f}</td>"
            f"<td>{float(row['Positive_Fold_Rate']):.2f}</td>"
            f"<td>{float(row['Negative_Fold_Rate']):.2f}</td>"
            f'<td><span class="status-badge {badge_cls}">{label}</span></td>'
            "</tr>"
        )

    st.markdown(
        f"""
        <div class="ex-card">
            <h4>Coefficient Stability</h4>
            <div class="ex-table-wrap">
                <table class="ex-table">
                    <thead>
                        <tr>
                            <th>Feature</th>
                            <th>Coefficient Mean</th>
                            <th>Coefficient Std</th>
                            <th>Positive Fold Rate</th>
                            <th>Negative Fold Rate</th>
                            <th>Direction Stability</th>
                        </tr>
                    </thead>
                    <tbody>{"".join(rows_html)}</tbody>
                </table>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dx_card(shap_global: pd.DataFrame) -> None:
    ranks = {}
    for _, row in shap_global.iterrows():
        feature = row.get("Feature")
        rank = row.get("Rank")
        if pd.notna(feature) and pd.notna(rank):
            ranks[str(feature)] = int(rank)
    wanted = ["Dx_HPV", "Dx_Cancer", "Dx", "Dx_CIN"]
    chips = "".join(f'<span class="dx-chip">{feature} · SHAP rank {ranks.get(feature, "-")}</span>' for feature in wanted)
    st.markdown(
        f"""
        <div class="ex-card">
            <h4>Dx Features</h4>
            <div class="dx-chips">{chips}</div>
            <p>Dx variables contribute to prediction but are not the dominant feature group.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_fn_chart(fn_df: pd.DataFrame) -> None:
    required_cols = {"Feature", "Mean_Abs_SHAP_TP", "Mean_Abs_SHAP_FN"}
    if not required_cols.issubset(set(fn_df.columns)):
        soft_fallback("Explainability output unavailable")
        return

    focus = ["Dx_HPV", "Dx_Cancer", "Dx_CIN", "Dx", "STDs_HIV", "Hormonal_Contraceptives_years"]
    view = fn_df[fn_df["Feature"].isin(focus)].copy()
    if view.empty:
        soft_fallback("Explainability output unavailable")
        return
    view = view.sort_values("Mean_Abs_SHAP_TP", ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=view["Mean_Abs_SHAP_TP"],
            y=view["Feature"],
            orientation="h",
            name="TP",
            marker={"color": "#FD3488"},
            hovertemplate="<b>%{y}</b><br>TP mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=view["Mean_Abs_SHAP_FN"],
            y=view["Feature"],
            orientation="h",
            name="FN",
            marker={"color": "#7262F9"},
            hovertemplate="<b>%{y}</b><br>FN mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F3F2FF",
        margin={"l": 10, "r": 15, "t": 8, "b": 20},
        xaxis_title="Mean |SHAP|",
        yaxis_title="",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
        legend={"orientation": "h", "y": 1.1, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.1)")
    fig.update_yaxes(showgrid=False)

    st.markdown('<div class="ex-card"><h4>False Negative Patterns</h4>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        """
        <p>False negatives often lack strong Dx/HIV-related positive SHAP signals.</p>
        <p>Bu gözlemsel model açıklamasıdır; klinik nedensellik iddiası değildir.</p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render(context: dict) -> None:
    _inject_page_styles()
    shap_global = context["shap_global_df"]
    coef_df = context["coef_df"]
    stability_df = context["coef_stability_df"]
    fn_df = context["fn_shap_df"]

    st.markdown('<h1 class="ex-title">Model Açıklanabilirliği</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="ex-subtitle">LogReg-L2 · Out-of-Fold SHAP + Coefficient Analysis</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ex-strip">SHAP model davranışını açıklar; klinik nedensellik göstermez.</div>',
        unsafe_allow_html=True,
    )

    if shap_global.empty:
        soft_fallback("Explainability output unavailable")
        return

    global_img, beeswarm_img = _get_shap_assets()

    top_left, top_right = st.columns(2, gap="large")
    with top_left:
        st.markdown('<div class="ex-card"><h4>Global SHAP Overview</h4>', unsafe_allow_html=True)
        if global_img is not None:
            st.image(str(global_img), use_container_width=True)
        else:
            st.plotly_chart(_fallback_shap_chart(shap_global), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    with top_right:
        st.markdown(
            """
            <div class="ex-card ex-key">
                <h4>Key Findings</h4>
                <ul>
                    <li>Hormonal feature family dominant.</li>
                    <li>STD / sexual-history features meaningful.</li>
                    <li>Dx features contribute but are not dominant.</li>
                    <li>Missingness indicators carry predictive signal.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ex-card"><h4>SHAP Summary</h4>', unsafe_allow_html=True)
    if beeswarm_img is not None:
        st.image(str(beeswarm_img), use_container_width=True)
        st.markdown(
            "<p>Sağ taraf Biopsy=1 yönünde katkıyı, sol taraf Biopsy=0 yönünde katkıyı gösterir.</p>",
            unsafe_allow_html=True,
        )
    else:
        soft_fallback("Explainability output unavailable")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="ex-warning">
            <b>Önemli yorumlama notu</b>
            <code>hormonal_answered</code> bir klinik risk faktörü değildir.
            Bu değişken veri mevcudiyetini / yanıtlanma durumunu temsil eder.
            Yüksek SHAP importance, klinik nedensellik olarak yorumlanmamalıdır.
        </div>
        """,
        unsafe_allow_html=True,
    )

    positive_order = [
        "hormonal_answered",
        "Hormonal_Contraceptives_years",
        "STDs_HIV",
        "Dx_CIN",
        "Dx_HPV",
    ]
    negative_order = [
        "STDs_syphilis",
        "STDs_vaginal_condylomatosis",
        "STDs_HPV",
        "std_duration",
        "Early_sexual_debut_flag",
    ]
    coef_required = {"Feature", "Coefficient"}
    if coef_required.issubset(set(coef_df.columns)) and not coef_df.empty:
        positive_df = coef_df[coef_df["Feature"].isin(positive_order)].copy()
        negative_df = coef_df[coef_df["Feature"].isin(negative_order)].copy()
        positive_df["Feature"] = pd.Categorical(positive_df["Feature"], categories=positive_order, ordered=True)
        negative_df["Feature"] = pd.Categorical(negative_df["Feature"], categories=negative_order, ordered=True)
        positive_df = positive_df.sort_values("Feature", ascending=True)
        negative_df = negative_df.sort_values("Feature", ascending=True)

        st.markdown('<div class="ex-card"><h4>Coefficient Direction</h4>', unsafe_allow_html=True)
        col_pos, col_neg = st.columns(2, gap="large")
        with col_pos:
            st.markdown("**Top Positive Coefficients**")
            st.plotly_chart(
                _coefficient_chart(positive_df, "#FD3488", "Absolute Coefficient (positive)"),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with col_neg:
            st.markdown("**Top Negative Coefficients**")
            st.plotly_chart(
                _coefficient_chart(negative_df, "#7262F9", "Absolute Coefficient (negative)"),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        st.markdown(
            "<p>Coefficient direction is model-specific association, not causal effect.</p>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        soft_fallback("Explainability output unavailable")

    if not stability_df.empty:
        _render_stability_table(stability_df, shap_global)
    else:
        soft_fallback("Explainability output unavailable")

    _render_dx_card(shap_global)

    if not fn_df.empty:
        _render_fn_chart(fn_df)
    else:
        soft_fallback("Explainability output unavailable")

    st.markdown(
        """
        <div class="ex-card">
            <h4>Interpretability Warning</h4>
            <p>Bu açıklamalar model davranışını özetler, klinik nedensellik veya tedavi etkisi çıkarımı için kullanılmamalıdır.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
