from __future__ import annotations

import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.image_loader import image_records


def _record_map() -> dict[str, dict]:
    records = image_records("preprocessing/")
    return {rec["relative"].split("/")[-1]: rec for rec in records}


def _show_image(record_map: dict[str, dict], key: str, title: str, note: str = "") -> None:
    st.markdown(f"### {title}")
    rec = record_map.get(key)
    if rec and rec.get("exists"):
        st.image(str(rec["path"]), use_container_width=True)
    else:
        soft_fallback("Görsel çıktı bu ortamda yüklenemedi.")
    if note:
        st.markdown(f'<div class="soft-note">{note}</div>', unsafe_allow_html=True)


def render(_: dict) -> None:
    st.subheader("Preprocessing Anlatısı")

    flow_steps = [
        "Raw Data",
        "Logical Consistency Filtering",
        "Domain-Aware Missingness Handling",
        "Feature Engineering",
        "Leakage Removal",
        "Fold-Safe Preprocessing",
        "Model-Ready Matrix",
    ]

    for i, step in enumerate(flow_steps):
        st.markdown(f'<div class="flow-step">{step}</div>', unsafe_allow_html=True)
        if i < len(flow_steps) - 1:
            st.markdown('<div class="flow-arrow">↓</div>', unsafe_allow_html=True)

    record_map = _record_map()
    if not record_map:
        soft_fallback("Output unavailable: preprocessing görsel indeksi bulunamadı.")
        return

    col1, col2 = st.columns(2)
    with col1:
        _show_image(
            record_map,
            "preprocessing_logical_filtering_ozeti.png",
            "Logical Filtering",
            "858 kayıttan 2 gözlem domain consistency nedeniyle çıkarılmıştır.",
        )
        _show_image(
            record_map,
            "preprocessing_feature_engineering_ozeti.png",
            "Feature Engineering",
            "12 engineered feature ile missingness ve semantik yapı explicit hale getirilmiştir.",
        )
    with col2:
        _show_image(
            record_map,
            "preprocessing_imputation_strategy_tablosu.png",
            "Domain-Aware Imputation",
            "Global tek bir dolgu stratejisi yerine blok bazlı yaklaşım kullanılmıştır.",
        )
        _show_image(
            record_map,
            "preprocessing_leakage_drop_karari.png",
            "Leakage Sınırı",
            "Biopsy/Hinselmann/Schiller/Citology predictor setinden çıkarılmıştır.",
        )

    _show_image(
        record_map,
        "preprocessing_final_feature_groups_tablosu.png",
        "Final Feature Grupları",
        "Model giriş matrisi 41 feature ile oluşturulmuştur.",
    )
    _show_image(
        record_map,
        "preprocessing_model_features_correlation_heatmap.png",
        "Model Feature Korelasyon Heatmap",
        "Modele giren tüm feature'lar arası Pearson korelasyonu; hücrelerde sayısal değerler gösterilir.",
    )
