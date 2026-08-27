from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.constants import PRIMARY_THRESHOLD
from streamlit_app.utils.local_shap import (
    SHAP_AVAILABLE,
    SHAP_UNAVAILABLE_MESSAGE,
    explain_single_patient,
    is_missingness_indicator,
    pretty_feature_name,
)
from streamlit_app.utils.prediction import (
    RAW_FEATURE_GROUPS,
    predict_batch,
    predict_single,
    template_input_row,
)
from streamlit_app.utils.validation import (
    SOFT_WARNING_FIELDS,
    compute_observed_ranges,
    validate_batch_inputs,
    validate_patient_input,
)

UI_FEATURE_GROUPS = {
    "Temel Bilgiler": RAW_FEATURE_GROUPS["Demographic"],
    "Cinsel Öykü": RAW_FEATURE_GROUPS["Sexual History"],
    "Sigara": RAW_FEATURE_GROUPS["Smoking"],
    "Hormonal / IUD": RAW_FEATURE_GROUPS["Hormonal Contraceptives"] + RAW_FEATURE_GROUPS["IUD"],
    "STD / CYBH": RAW_FEATURE_GROUPS["STDs"],
    "Geçmiş Tanılar": RAW_FEATURE_GROUPS["Dx"],
}


FIELD_CONFIG = {
    "Age": {"type": "integer", "label": "Yaş", "step": 1, "format": "%d", "min_value": 0},
    "Num of pregnancies": {
        "type": "integer",
        "label": "Gebelik sayısı",
        "step": 1,
        "format": "%d",
        "min_value": 0,
    },
    "Number of sexual partners": {
        "type": "integer",
        "label": "Cinsel partner sayısı",
        "step": 1,
        "format": "%d",
        "min_value": 0,
    },
    "First sexual intercourse": {
        "type": "integer",
        "label": "İlk cinsel ilişki yaşı",
        "step": 1,
        "format": "%d",
        "min_value": 0,
    },
    "Smokes": {"type": "binary", "label": "Sigara kullanımı"},
    "Smokes (years)": {
        "type": "continuous",
        "label": "Sigara kullanım süresi (yıl)",
        "step": 0.5,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "Smokes (packs/year)": {
        "type": "continuous",
        "label": "Paket-yıl",
        "step": 0.1,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "Hormonal Contraceptives": {"type": "binary", "label": "Hormonal kontraseptif kullanımı"},
    "Hormonal Contraceptives (years)": {
        "type": "continuous",
        "label": "Hormonal kontraseptif kullanım süresi (yıl)",
        "step": 0.5,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "IUD": {"type": "binary", "label": "RİA (IUD) kullanımı"},
    "IUD (years)": {
        "type": "continuous",
        "label": "RİA (IUD) kullanım süresi (yıl)",
        "step": 0.5,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "STDs": {"type": "binary", "label": "CYBH öyküsü"},
    "STDs (number)": {
        "type": "integer",
        "label": "CYBH sayısı",
        "step": 1,
        "format": "%d",
        "min_value": 0,
    },
    "STDs:condylomatosis": {"type": "binary", "label": "CYBH: Kondilomatozis"},
    "STDs:cervical condylomatosis": {"type": "binary", "label": "CYBH: Servikal kondilomatozis"},
    "STDs:vaginal condylomatosis": {"type": "binary", "label": "CYBH: Vajinal kondilomatozis"},
    "STDs:vulvo-perineal condylomatosis": {
        "type": "binary",
        "label": "CYBH: Vulvo-perineal kondilomatozis",
    },
    "STDs:syphilis": {"type": "binary", "label": "CYBH: Sifiliz"},
    "STDs:pelvic inflammatory disease": {"type": "binary", "label": "CYBH: Pelvik inflamatuar hastalık"},
    "STDs:genital herpes": {"type": "binary", "label": "CYBH: Genital herpes"},
    "STDs:molluscum contagiosum": {"type": "binary", "label": "CYBH: Molluscum contagiosum"},
    "STDs:AIDS": {"type": "binary", "label": "CYBH: AIDS"},
    "STDs:HIV": {"type": "binary", "label": "CYBH: HIV"},
    "STDs:Hepatitis B": {"type": "binary", "label": "CYBH: Hepatit B"},
    "STDs:HPV": {"type": "binary", "label": "CYBH: HPV"},
    "STDs: Number of diagnosis": {
        "type": "integer",
        "label": "CYBH tanı sayısı",
        "step": 1,
        "format": "%d",
        "min_value": 0,
    },
    "STDs: Time since first diagnosis": {
        "type": "continuous",
        "label": "İlk CYBH tanısından beri geçen süre",
        "step": 0.5,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "STDs: Time since last diagnosis": {
        "type": "continuous",
        "label": "Son CYBH tanısından beri geçen süre",
        "step": 0.5,
        "format": "%.1f",
        "min_value": 0.0,
    },
    "Dx:Cancer": {"type": "binary", "label": "Geçmiş tanı: Kanser"},
    "Dx:CIN": {"type": "binary", "label": "Geçmiş tanı: CIN"},
    "Dx:HPV": {"type": "binary", "label": "Geçmiş tanı: HPV"},
    "Dx": {"type": "binary", "label": "Geçmiş tanı (genel)"},
}

BINARY_OPTIONS = {"Hayır": 0.0, "Evet": 1.0}


def _render_validation_card(
    title: str,
    messages: list[str],
    *,
    kind: str,
    footer: str = "",
) -> None:
    card_class = "validation-error-card" if kind == "error" else "validation-warning-card"
    items = "".join(f"<li>⚠ {escape(message)}</li>" for message in messages)
    footer_html = f'<p class="validation-footnote">{escape(footer)}</p>' if footer else ""
    st.markdown(
        f"""
        <div class="{card_class}">
            <p class="validation-title">{escape(title)}</p>
            <ul class="validation-list">{items}</ul>
            {footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_field_config(feature: str) -> dict:
    return FIELD_CONFIG.get(
        feature,
        {
            "type": "continuous",
            "label": feature,
            "step": 0.1,
            "format": "%.1f",
            "min_value": 0.0,
        },
    )


def _render_field_error(error_text: str | None) -> None:
    if not error_text:
        return
    st.markdown(
        f'<div class="field-error-text">{escape(error_text)}</div>',
        unsafe_allow_html=True,
    )


def _binary_input(label: str, feature: str, value: float, error_text: str | None) -> float:
    default_numeric = 0.0 if value != value else float(value)
    default_option = "Evet" if default_numeric >= 0.5 else "Hayır"
    selected = st.selectbox(
        label,
        options=list(BINARY_OPTIONS.keys()),
        index=list(BINARY_OPTIONS.keys()).index(default_option),
        help=f"Ham özellik adı: {feature}",
        key=f"pred_{feature}",
    )
    _render_field_error(error_text)
    return float(BINARY_OPTIONS[selected])


def _integer_input(
    label: str,
    feature: str,
    value: float,
    min_value: int,
    step: int,
    fmt: str,
    error_text: str | None,
) -> float:
    default_val = int(round(float(value)))
    selected = st.number_input(
        label,
        min_value=min_value,
        value=default_val,
        step=step,
        format=fmt,
        help=f"Ham özellik adı: {feature}",
        key=f"pred_{feature}",
    )
    _render_field_error(error_text)
    return float(selected)


def _continuous_input(
    label: str,
    feature: str,
    value: float,
    min_value: float,
    step: float,
    fmt: str,
    error_text: str | None,
) -> float:
    selected = st.number_input(
        label,
        min_value=min_value,
        value=float(value),
        step=step,
        format=fmt,
        help=f"Ham özellik adı: {feature}",
        key=f"pred_{feature}",
    )
    _render_field_error(error_text)
    return float(selected)


def _render_feature_input(feature: str, value: float, error_text: str | None) -> float:
    config = _get_field_config(feature)
    label = config["label"]
    field_type = config["type"]

    if field_type == "binary":
        return _binary_input(label, feature, value, error_text)
    if field_type == "integer":
        return _integer_input(
            label,
            feature,
            value,
            int(config.get("min_value", 0)),
            int(config.get("step", 1)),
            str(config.get("format", "%d")),
            error_text,
        )
    return _continuous_input(
        label,
        feature,
        value,
        float(config.get("min_value", 0.0)),
        float(config.get("step", 0.1)),
        str(config.get("format", "%.1f")),
        error_text,
    )


def _state_value(feature: str, default_value: float) -> float:
    key = f"pred_{feature}"
    if key not in st.session_state:
        return float(default_value)

    value = st.session_state[key]
    config = _get_field_config(feature)
    if config["type"] == "binary":
        if value in BINARY_OPTIONS:
            return float(BINARY_OPTIONS[value])
        return float(default_value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default_value)


def _build_preview_row(defaults: dict) -> dict:
    row = defaults.copy()
    for feature in defaults:
        row[feature] = _state_value(feature, defaults[feature])
    return row


def _prepare_batch_raw_df(batch_df: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    if batch_df.empty:
        return pd.DataFrame(columns=list(defaults.keys()))
    prepared = pd.DataFrame([defaults] * len(batch_df), index=batch_df.index)
    for col in batch_df.columns:
        if col in prepared.columns:
            prepared[col] = pd.to_numeric(batch_df[col], errors="coerce")
    return prepared


def _inject_prediction_result_styles() -> None:
    st.markdown(
        """
        <style>
        .prediction-hero-card {
            background: linear-gradient(145deg, #241844 0%, #33235e 58%, #44307b 100%);
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 20px;
            padding: 1rem 1.05rem;
            color: #FFFFFF;
            margin-top: 0.85rem;
        }
        .prediction-hero-card .hero-title {
            margin: 0;
            font-size: 1.08rem;
            font-weight: 700;
            color: #ECE3FF;
        }
        .prediction-hero-card .hero-label {
            margin-top: 0.75rem;
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #CDBEF9;
        }
        .prediction-hero-card .hero-value {
            margin: 0.22rem 0 0 0;
            font-size: clamp(2rem, 4.2vw, 2.95rem);
            line-height: 1.03;
            font-weight: 800;
            color: #FFFFFF;
            white-space: normal;
            overflow: visible;
        }
        .prediction-hero-card .hero-sub {
            margin-top: 0.44rem;
            color: #DFD3FF;
            font-size: 0.9rem;
            white-space: normal;
        }
        .prediction-kpi-card {
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.16);
            border-radius: 16px;
            padding: 0.82rem 0.86rem;
            min-height: 100%;
        }
        .prediction-kpi-card .kpi-label {
            margin: 0;
            color: #6A56A0;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .prediction-kpi-card .kpi-value {
            margin: 0.22rem 0 0 0;
            color: #241844;
            font-size: 1.35rem;
            line-height: 1.13;
            font-weight: 800;
            white-space: normal;
            overflow: visible;
            word-break: normal;
        }
        .prediction-kpi-card .kpi-sub {
            margin: 0.25rem 0 0 0;
            color: #6A56A0;
            font-size: 0.8rem;
            line-height: 1.4;
            white-space: normal;
            overflow: visible;
            word-break: normal;
        }
        .prediction-badge {
            display: inline-block;
            border-radius: 999px;
            border: 1px solid rgba(253,52,136,.28);
            background: rgba(253,52,136,.12);
            color: #9E2266;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.2rem 0.58rem;
            margin-top: 0.45rem;
        }
        .prediction-explanation-card {
            margin-top: 0.8rem;
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.16);
            border-radius: 16px;
            padding: 0.86rem 0.92rem;
            color: #4C3B74;
            font-size: 0.88rem;
            line-height: 1.5;
            white-space: normal;
        }
        .shap-card {
            margin-top: 0.9rem;
            background: #FFFFFF;
            border: 1px solid rgba(114,98,249,.16);
            border-radius: 16px;
            padding: 0.88rem 0.92rem;
        }
        .shap-card h4 {
            margin: 0;
            color: #2D1E51;
            font-size: 1rem;
            font-weight: 700;
        }
        .shap-note {
            margin-top: 0.35rem;
            color: #6A56A0;
            font-size: 0.82rem;
            line-height: 1.45;
        }
        .missingness-badge {
            display: inline-block;
            margin-top: 0.26rem;
            border-radius: 999px;
            border: 1px solid rgba(114,98,249,.28);
            background: #F3F2FF;
            color: #4D3AA3;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.16rem 0.48rem;
        }
        .interpret-warning {
            margin-top: 0.85rem;
            background: linear-gradient(145deg, #F9EEFF 0%, #FDE6F3 100%);
            border: 1px solid rgba(253,52,136,.24);
            border-radius: 14px;
            color: #5B3566;
            padding: 0.76rem 0.86rem;
            font-size: 0.86rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(label: str, value: str, subtitle: str = "", badge: str = "") -> None:
    subtitle_html = f'<p class="kpi-sub">{escape(subtitle)}</p>' if subtitle else ""
    badge_html = f'<span class="prediction-badge">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="prediction-kpi-card">
            <p class="kpi-label">{escape(label)}</p>
            <p class="kpi-value">{escape(value)}</p>
            {subtitle_html}
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_score_figure(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[threshold],
            y=[""],
            orientation="h",
            marker={"color": "#7262F9"},
            width=0.35,
            hovertemplate="Biopsy=0 yonu: %{x:.4f}<extra></extra>",
            name="Biopsy=0 yonu",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[1 - threshold],
            y=[""],
            orientation="h",
            base=threshold,
            marker={"color": "#FD3488"},
            width=0.35,
            hovertemplate="Biopsy=1 yonu: %{x:.4f}<extra></extra>",
            name="Biopsy=1 yonu",
        )
    )
    fig.add_vline(
        x=threshold,
        line={"color": "#241844", "width": 2, "dash": "dash"},
        annotation_text=f"Esik {threshold:.2f}",
        annotation_position="top",
    )
    fig.add_trace(
        go.Scatter(
            x=[probability],
            y=[""],
            mode="markers+text",
            marker={"size": 14, "color": "#241844", "line": {"color": "#FFFFFF", "width": 2}},
            text=[f"Hasta: {probability:.4f}"],
            textposition="bottom center",
            hovertemplate="Model probability: %{x:.4f}<extra></extra>",
            name="Hasta skoru",
        )
    )
    fig.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin={"l": 10, "r": 10, "t": 25, "b": 30},
        xaxis={
            "range": [0, 1],
            "tickvals": [0, threshold, 1],
            "ticktext": ["0.0", f"{threshold:.2f}", "1.0"],
            "showgrid": False,
            "zeroline": False,
        },
        yaxis={"showticklabels": False, "showgrid": False, "zeroline": False},
        legend={"orientation": "h", "y": 1.2, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
    )
    return fig


def _build_local_waterfall(contrib_df: pd.DataFrame, expected_value: float, top_n: int = 11) -> go.Figure:
    top = contrib_df.nlargest(top_n, "abs_shap").copy()
    other = contrib_df.loc[~contrib_df.index.isin(top.index), "shap_value"].sum()
    rows: list[tuple[str, float]] = [(row["feature"], float(row["shap_value"])) for _, row in top.iterrows()]
    if abs(float(other)) > 1e-12:
        rows.append(("other_features", float(other)))

    x = ["Base (logit)"] + [name for name, _ in rows] + ["Final (logit)"]
    y = [expected_value] + [value for _, value in rows] + [0.0]
    measure = ["absolute"] + ["relative"] * len(rows) + ["total"]
    colors = ["#241844"] + ["#FD3488" if value >= 0 else "#7262F9" for _, value in rows] + ["#241844"]

    fig = go.Figure(
        go.Waterfall(
            x=x,
            y=y,
            measure=measure,
            connector={"line": {"color": "rgba(58,39,97,0.35)"}},
            decreasing={"marker": {"color": "#7262F9"}},
            increasing={"marker": {"color": "#FD3488"}},
            totals={"marker": {"color": "#241844"}},
            text=[f"{val:+.3f}" for val in y],
            textposition="outside",
            hovertemplate="%{x}<br>Katki: %{y:+.4f}<extra></extra>",
        )
    )
    fig.update_traces(marker={"color": colors})
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin={"l": 10, "r": 10, "t": 20, "b": 30},
        yaxis_title="Logit katkisi",
        xaxis_title="Feature katkilari",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
    )
    return fig


def _build_local_shap_bar(contrib_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    view = contrib_df.nlargest(top_n, "abs_shap").copy().sort_values("shap_value")
    colors = ["#FD3488" if val > 0 else "#7262F9" for val in view["shap_value"]]
    fig = go.Figure(
        go.Bar(
            x=view["shap_value"],
            y=view["feature"],
            orientation="h",
            marker={"color": colors},
            hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line={"color": "#241844", "width": 1.4})
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin={"l": 10, "r": 10, "t": 20, "b": 30},
        xaxis_title="SHAP value",
        yaxis_title="Feature",
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": "#3A2761"},
    )
    return fig


def _render_contributor_table(
    title: str,
    df: pd.DataFrame,
    *,
    column_name_map: dict[str, str],
    ascending: bool,
) -> None:
    if df.empty:
        st.markdown(
            f"""
            <div class="shap-card">
                <h4>{escape(title)}</h4>
                <p class="shap-note">Bu vakada ilgili yonde katkili feature bulunamadi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if ascending:
        top_df = df.nsmallest(3, "shap_value")
    else:
        top_df = df.nlargest(3, "shap_value")

    rows_html = []
    for _, row in top_df.iterrows():
        feature = str(row["feature"])
        display_name = pretty_feature_name(feature, column_name_map)
        value_text = f"{float(row['feature_value']):.4f}"
        shap_text = f"{float(row['shap_value']):+.4f}"
        missingness_badge = (
            '<span class="missingness-badge">Veri mevcudiyeti gostergesi</span>'
            if is_missingness_indicator(feature)
            else ""
        )
        missingness_note = (
            '<div class="shap-note">Bu degisken klinik risk faktoru degil, bilginin mevcut olup olmadigini temsil eder.</div>'
            if is_missingness_indicator(feature)
            else ""
        )
        rows_html.append(
            f"""
            <div style="border:1px solid rgba(114,98,249,.14);border-radius:12px;padding:0.6rem 0.7rem;margin-top:0.5rem;">
                <div style="font-weight:700;color:#2D1E51;">{escape(display_name)}</div>
                <div style="font-size:0.74rem;color:#7A68AC;">Raw feature: {escape(feature)}</div>
                {missingness_badge}
                <div style="margin-top:0.32rem;color:#4C3B74;font-size:0.83rem;">Value: {value_text}</div>
                <div style="color:#4C3B74;font-size:0.83rem;">SHAP: {shap_text}</div>
                {missingness_note}
            </div>
            """
        )

    st.markdown(
        f"""
        <div class="shap-card">
            <h4>{escape(title)}</h4>
            {''.join(rows_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render(context: dict) -> None:
    bundle = context["model_bundle"]
    data_df = context["local_dataset_df"]
    _inject_prediction_result_styles()

    st.subheader("Model Tahmini")
    st.markdown(
        '<div class="soft-note">User Input → Final Preprocessing → LogReg-L2 → predict_proba → Biopsy positive probability → threshold=0.50</div>',
        unsafe_allow_html=True,
    )

    if bundle is None or data_df.empty:
        soft_fallback("Output unavailable: model artifact veya local dataset yüklenemedi.")
        return

    defaults = template_input_row(data_df)
    observed_ranges = compute_observed_ranges(
        data_df, fields=list(SOFT_WARNING_FIELDS.keys())
    )
    preview_row = _build_preview_row(defaults)
    preview_validation = validate_patient_input(preview_row, observed_ranges)
    preview_field_errors = {
        field: messages[0]
        for field, messages in preview_validation.get("field_errors", {}).items()
        if messages
    }

    user_row = defaults.copy()

    for group, features in UI_FEATURE_GROUPS.items():
        with st.expander(group, expanded=(group in {"Temel Bilgiler", "Geçmiş Tanılar"})):
            columns = st.columns(3)
            for idx, feature in enumerate(features):
                if feature not in defaults:
                    continue
                with columns[idx % len(columns)]:
                    user_row[feature] = _render_feature_input(
                        feature,
                        defaults[feature],
                        preview_field_errors.get(feature),
                    )

    single_result = None
    if st.button("Tahmin Et", use_container_width=True):
        single_result = validate_patient_input(user_row, observed_ranges)
        errors = single_result["errors"]
        warnings = single_result["warnings"]

        if errors:
            _render_validation_card(
                "Girdi tutarsızlığı",
                errors,
                kind="error",
                footer="Lütfen işaretlenen alanları düzeltip tekrar deneyin.",
            )
        else:
            if warnings:
                _render_validation_card(
                    "Alışılmadık değer uyarısı",
                    warnings,
                    kind="warning",
                    footer="Tahmin üretildi; ancak bu değerler için güvenilirlik düşebilir.",
                )
            proba = predict_single(bundle, user_row)
            decision_is_positive = proba >= PRIMARY_THRESHOLD
            decision_text = (
                "Esik uzerinde - model Biopsy=1 sinifini tahmin etti."
                if decision_is_positive
                else "Esik altinda - model Biopsy=0 sinifini tahmin etti."
            )
            diff = float(proba - PRIMARY_THRESHOLD)
            pp_distance = abs(diff) * 100.0
            near_boundary = abs(diff) < 0.05

            st.markdown(
                f"""
                <div class="prediction-hero-card">
                    <p class="hero-title">Tahmin Sonucu</p>
                    <div class="hero-label">Model olasiligi</div>
                    <p class="hero-value">{proba * 100:.2f}%</p>
                    <p class="hero-sub">Karar esigi: {PRIMARY_THRESHOLD * 100:.2f}%</p>
                    <p class="hero-sub">{decision_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            row1_col1, row1_col2, row1_col3 = st.columns(3)
            with row1_col1:
                _render_kpi_card(
                    "Probability",
                    f"{proba:.4f}",
                    subtitle=f"Model output probability: %{proba * 100:.2f}",
                )
            with row1_col2:
                _render_kpi_card(
                    "Threshold",
                    f"{PRIMARY_THRESHOLD:.4f}",
                    subtitle=f"Karar esigi: %{PRIMARY_THRESHOLD * 100:.2f}",
                )
            with row1_col3:
                diff_direction = "ustunde" if diff >= 0 else "altinda"
                _render_kpi_card(
                    "Difference",
                    f"{diff:+.4f}",
                    subtitle=f"Model cikti karar esiginin yalnizca {pp_distance:.2f} yuzde puan {diff_direction}.",
                    badge="Karar sinirina yakin tahmin" if near_boundary else "",
                )

            st.plotly_chart(
                _build_score_figure(probability=proba, threshold=PRIMARY_THRESHOLD),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            st.markdown(
                f"""
                <div class="prediction-explanation-card">
                    Model, girilen ozellikler icin Biopsy=1 olasiligini %{proba * 100:.2f} olarak hesapladı.
                    Karar esigi %{PRIMARY_THRESHOLD * 100:.2f} oldugu icin sinif tahmini
                    {"Biopsy=1" if decision_is_positive else "Biopsy=0"} oldu.
                    <br><br>
                    Bu deger klinik tani veya gercek hastalik olasiligi olarak yorumlanmamalidir.
                </div>
                """,
                unsafe_allow_html=True,
            )

            local_shap = explain_single_patient(bundle, user_row)
            if local_shap is None or local_shap.additivity_error > 1e-3:
                if local_shap is not None:
                    print(
                        "[dashboard:local_shap] additivity check failed with error="
                        f"{local_shap.additivity_error:.6f}"
                    )
                fallback_message = (
                    SHAP_UNAVAILABLE_MESSAGE if not SHAP_AVAILABLE else "Local explanation unavailable."
                )
                st.markdown(
                    """
                    <div class="shap-card">
                        <h4>Bu tahmini hangi degiskenler etkiledi?</h4>
                        <p class="shap-note">{fallback_message}</p>
                    </div>
                    """.format(fallback_message=escape(fallback_message)),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="shap-card">
                        <h4>Bu tahmini hangi degiskenler etkiledi?</h4>
                        <p class="shap-note">Pozitif katkilar Biopsy=1 yonune, negatif katkilar Biopsy=0 yonune iter.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                contrib_df = local_shap.contributions.copy()
                contrib_for_plot = contrib_df.copy()
                contrib_for_plot["feature"] = contrib_for_plot["feature"].map(
                    lambda f: pretty_feature_name(str(f), bundle.column_name_map)
                )
                try:
                    waterfall = _build_local_waterfall(
                        contrib_for_plot,
                        expected_value=local_shap.expected_value,
                    )
                    st.plotly_chart(
                        waterfall,
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                except Exception as exc:
                    print(f"[dashboard:local_shap] waterfall rendering failed: {exc}")
                    st.plotly_chart(
                        _build_local_shap_bar(
                            contrib_for_plot,
                            top_n=12,
                        ),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                    st.markdown(
                        '<div class="shap-note">Local SHAP Contributions: Pozitif SHAP degerleri model ciktisini Biopsy=1 yonune, negatif SHAP degerleri Biopsy=0 yonune iter.</div>',
                        unsafe_allow_html=True,
                    )

                pos_col, neg_col = st.columns(2)
                with pos_col:
                    _render_contributor_table(
                        "Biopsy=1 yonune en fazla itenler",
                        contrib_df,
                        column_name_map=bundle.column_name_map,
                        ascending=False,
                    )
                with neg_col:
                    _render_contributor_table(
                        "Biopsy=0 yonune en fazla itenler",
                        contrib_df,
                        column_name_map=bundle.column_name_map,
                        ascending=True,
                    )

                st.markdown(
                    f"""
                    <div class="shap-note">
                        SHAP additivity kontrolu: expected_value + sum(shap) = {local_shap.reconstructed_logit:.4f},
                        model logit output = {local_shap.logit:.4f},
                        mutlak fark = {local_shap.additivity_error:.6f}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                """
                <div class="interpret-warning">
                    SHAP degerleri modelin bu tahmini nasil olusturdugunu aciklar.
                    Bir degiskenin hastaliga neden oldugunu gostermez.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="warn-note">Bu model arastirma/egitim amaclidir; klinik tani araci degildir.</div>',
                unsafe_allow_html=True,
            )

    if not single_result and preview_validation["errors"]:
        _render_validation_card(
            "Girdi tutarsızlığı",
            preview_validation["errors"],
            kind="error",
            footer="Tahmin oluşturmak için alanları düzeltin.",
        )

    st.markdown("---")
    st.subheader("Batch CSV Testi")
    st.markdown(
        '<div class="soft-note">Her satır için aynı mantıksal doğrulama uygulanır. Hard-invalid satırlarda tahmin üretilmez.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Batch tahmin için CSV dosyası yükleyin",
        type=["csv"],
        key="pred_batch_uploader",
    )
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception:
            soft_fallback("CSV dosyası okunamadı. Lütfen geçerli bir CSV yükleyin.")
            return

        st.caption(f"Yüklenen satır sayısı: {len(batch_df)}")
        if st.button("Batch Tahmin Et", use_container_width=True, key="pred_batch_btn"):
            prepared_raw = _prepare_batch_raw_df(batch_df, defaults)
            validated = validate_batch_inputs(prepared_raw, observed_ranges=observed_ranges)

            result_df = batch_df.copy()
            result_df["validation_status"] = validated["validation_status"]
            result_df["validation_messages"] = validated["validation_messages"]
            result_df["prediction_probability"] = pd.NA
            result_df["predicted_class"] = pd.NA

            valid_mask = result_df["validation_status"] != "invalid"
            if valid_mask.any():
                batch_probas = predict_batch(bundle, prepared_raw.loc[valid_mask])
                result_df.loc[valid_mask, "prediction_probability"] = (
                    batch_probas.astype(float).round(6).to_numpy()
                )
                result_df.loc[valid_mask, "predicted_class"] = batch_probas.apply(
                    lambda p: (
                        "Esik uzerinde - Biopsy=1"
                        if float(p) >= PRIMARY_THRESHOLD
                        else "Esik altinda - Biopsy=0"
                    )
                ).to_numpy()

            invalid_rows = int((result_df["validation_status"] == "invalid").sum())
            warning_rows = int((result_df["validation_status"] == "valid_with_warning").sum())
            if invalid_rows > 0:
                _render_validation_card(
                    "Girdi tutarsızlığı",
                    [f"{invalid_rows} satır mantıksal tutarsızlık nedeniyle bloklandı."],
                    kind="error",
                    footer="Hard-invalid satırlarda prediction_probability ve predicted_class boş bırakıldı.",
                )
            if warning_rows > 0:
                _render_validation_card(
                    "Alışılmadık değer uyarısı",
                    [f"{warning_rows} satır alışılmadık değer içeriyor; tahmin yine de üretildi."],
                    kind="warning",
                    footer="Bu satırlarda tahmin güvenilirliği düşebilir.",
                )

            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Sonucu CSV indir",
                data=result_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="batch_predictions_with_validation.csv",
                mime="text/csv",
            )
