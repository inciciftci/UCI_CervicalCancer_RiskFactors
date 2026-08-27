from __future__ import annotations

import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.image_loader import image_records


def _record_map() -> dict[str, dict]:
    records = image_records("eda/")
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
    st.subheader("EDA Anlatısı")
    record_map = _record_map()
    if not record_map:
        soft_fallback("Output unavailable: EDA görsel indeksi bulunamadı.")
        return

    col1, col2 = st.columns(2)
    with col1:
        _show_image(
            record_map,
            "eda_target_dagilimi_biopsy.png",
            "Hedef Dağılımı",
            "Biopsy sınıfı belirgin dengesizdir: 801 negatif, 55 pozitif (%6.43).",
        )
        _show_image(
            record_map,
            "eda_missing_values_barplot.png",
            "Eksik Değer Yapısı",
            "Eksik değerler tek tip değildir; domain-aware missingness yaklaşımı gerektirir.",
        )
    with col2:
        _show_image(
            record_map,
            "eda_numeric_histograms_panel.png",
            "Temel Sayısal Dağılımlar",
            "Dağılımlar imputasyon ve feature engineering kararları için incelenmiştir.",
        )
        _show_image(
            record_map,
            "eda_correlation_heatmap_full.png",
            "Feature İlişkileri",
            "Yüksek korelasyon gözlenen çiftlerde otomatik drop uygulanmamıştır.",
        )

    _show_image(
        record_map,
        "eda_correlation_with_biopsy.png",
        "Biopsy İlişki Görünümü",
        "Correlation ≠ admissible predictor: leakage riski taşıyan tarama/test sonuçları modele alınmamıştır.",
    )
