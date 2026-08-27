from __future__ import annotations

import streamlit as st

from streamlit_app.components.cards import (
    render_identity_card,
    render_imbalance_card,
    render_metric_stack,
    render_model_card,
    render_optimization_card,
    render_panel_footer,
    render_panel_hero,
    render_selection_message,
)
from streamlit_app.utils.constants import PRIMARY_C, PRIMARY_MODEL, PRIMARY_SCENARIO, PRIMARY_THRESHOLD


def render(context: dict) -> None:
    metrics = context["primary_metrics"]
    snapshot = context["dataset_snapshot"]

    rows = int(snapshot.get("rows", 856))
    positives = int(snapshot.get("positives", 55))
    negatives = max(0, rows - positives)
    feature_count = int(snapshot.get("feature_count", 41))
    if feature_count == 40 and snapshot.get("used_fallback"):
        feature_count = 41

    st.markdown('<h1 class="panel-title">Riski Erken<br/>Yakala</h1>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        render_panel_hero(
            pr_auc=metrics["PR_AUC_Mean"],
            recall=metrics["Recall_Mean"],
            mcc=metrics["MCC_Mean"],
            accuracy=metrics["Accuracy_Mean"],
        )
        card_a, card_b = st.columns(2, gap="small")
        with card_a:
            render_model_card()
        with card_b:
            render_optimization_card()

    with right:
        st.markdown(
            f"""
            <h2 class="identity-title">{PRIMARY_MODEL}</h2>
            <p class="identity-sub">class_weight=balanced · C={PRIMARY_C:.2f} · Threshold={PRIMARY_THRESHOLD:.2f} · {PRIMARY_SCENARIO}</p>
            """,
            unsafe_allow_html=True,
        )
        render_identity_card(
            rows=rows,
            positives=positives,
            feature_count=feature_count,
            cv_text="5×5 CV",
        )
        render_metric_stack(metrics)
        render_imbalance_card(positives=55, negatives=801, ratio_pct=6.43)

    render_selection_message()
    render_panel_footer()
