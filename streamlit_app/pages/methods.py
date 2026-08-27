from __future__ import annotations

from pathlib import Path

import streamlit as st

from streamlit_app.components.cards import soft_fallback
from streamlit_app.utils.image_loader import image_records


def _inject_page_styles() -> None:
    st.markdown(
        """
        <style>
        .vm-title {
            margin: 0;
            color: var(--deep-purple);
            font-size: clamp(1.8rem, 3.5vw, 2.4rem);
            font-weight: 800;
            line-height: 1.1;
        }
        .vm-subtitle {
            margin: 0.35rem 0 0.75rem 0;
            color: var(--secondary-purple);
            font-size: 0.92rem;
            font-weight: 600;
        }
        .vm-info-strip {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: var(--soft-surface);
            color: var(--text-purple);
            padding: 0.72rem 0.85rem;
            font-size: 0.86rem;
            margin-bottom: 0.85rem;
        }
        .vm-stat-card {
            border: 1px solid var(--border);
            border-radius: 16px;
            background: var(--surface);
            padding: 0.74rem 0.8rem;
            height: 100%;
        }
        .vm-stat-label {
            font-size: 0.74rem;
            color: var(--muted-purple);
            margin-bottom: 0.18rem;
            font-weight: 600;
        }
        .vm-stat-value {
            color: var(--deep-purple);
            font-size: 1.22rem;
            font-weight: 800;
            line-height: 1.08;
        }
        .vm-stat-note {
            margin-top: 0.22rem;
            color: var(--secondary-purple);
            font-size: 0.75rem;
            font-weight: 600;
        }
        .vm-section-title {
            margin: 1rem 0 0.55rem 0;
            color: var(--deep-purple);
            font-size: 1.26rem;
            font-weight: 800;
        }
        .vm-card {
            border: 1px solid var(--border);
            border-radius: 18px;
            background: var(--surface);
            padding: 0.85rem 0.9rem;
            margin-bottom: 0.7rem;
        }
        .vm-card h4 {
            margin: 0 0 0.38rem 0;
            color: var(--text-purple);
            font-size: 0.95rem;
        }
        .vm-card p {
            margin: 0;
            color: #5f4b83;
            font-size: 0.84rem;
            line-height: 1.45;
        }
        .vm-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.34rem;
            margin: 0.45rem 0;
        }
        .vm-chip {
            border-radius: 999px;
            border: 1px solid var(--border);
            background: var(--soft-surface);
            color: var(--text-purple);
            padding: 0.2rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .vm-warning {
            border: 1px solid rgba(253, 52, 136, 0.28);
            border-radius: 14px;
            background: var(--soft-pink);
            color: #6e2f67;
            padding: 0.72rem 0.82rem;
            font-size: 0.84rem;
            margin: 0.45rem 0 0.7rem 0;
        }
        .vm-stepper {
            border: 1px solid var(--border);
            border-radius: 18px;
            background: var(--surface);
            padding: 0.85rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
            margin-bottom: 0.6rem;
        }
        .vm-step {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--soft-surface);
            color: var(--text-purple);
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.4rem 0.55rem;
        }
        .vm-arrow {
            color: var(--secondary-purple);
            font-size: 0.9rem;
            font-weight: 800;
            padding: 0 0.05rem;
        }
        .vm-dual-list {
            border: 1px solid var(--border);
            border-radius: 18px;
            background: var(--surface);
            padding: 0.85rem 0.9rem;
            height: 100%;
        }
        .vm-dual-list h4 {
            margin: 0 0 0.4rem 0;
            color: var(--deep-purple);
        }
        .vm-dual-list ul {
            margin: 0;
            padding-left: 1.05rem;
            color: #5f4b83;
            font-size: 0.83rem;
            line-height: 1.52;
        }
        .vm-badge {
            display: inline-block;
            margin-bottom: 0.55rem;
            border-radius: 999px;
            background: var(--deep-purple);
            color: #fff;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.24rem 0.62rem;
        }
        .vm-flag-red {
            border-radius: 999px;
            border: 1px solid rgba(253, 52, 136, 0.35);
            background: #ffe9f5;
            color: #832a69;
            padding: 0.2rem 0.58rem;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .vm-flag-purple {
            border-radius: 999px;
            border: 1px solid rgba(114, 98, 249, 0.32);
            background: #f0ecff;
            color: #4f3f93;
            padding: 0.2rem 0.58rem;
            font-size: 0.72rem;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_record_map() -> dict[str, dict]:
    all_records = image_records("eda/") + image_records("preprocessing/")
    return {Path(rec["relative"]).name: rec for rec in all_records}


def _show_asset(record_map: dict[str, dict], key: str, fallback_text: str) -> None:
    rec = record_map.get(key)
    if rec and rec.get("exists"):
        st.image(str(rec["path"]), use_container_width=True)
        return
    soft_fallback(fallback_text)


def _stat_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="vm-stat-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="vm-stat-card">
            <div class="vm-stat-label">{label}</div>
            <div class="vm-stat-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _overview_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Veri Kalitesi</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Logical Consistency</h4>
                <p><b>858 → 856</b><br/>"First sexual intercourse > Age" kuralında 2 kayıt bulundu ve logical quality filter ile çıkarıldı.</p>
                <p style="margin-top:0.35rem;">Bu işlem generic outlier removal değil, domain consistency correction'dır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Duplicate Summary</h4>
                <p><b>23 duplicate · %2.68</b><br/>Exact row duplicates were identified.</p>
                <p style="margin-top:0.35rem;">Pipeline içinde otomatik olarak silinmediyse değerlendirme notu: not automatically removed.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Modeling Ready</h4>
                <p><b>0 NaN · 0 +Inf · 0 -Inf</b><br/>Final transformed feature matrix passed sanity checks.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _missingness_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Eksik Değer Yapısı</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        _show_asset(
            record_map,
            "eda_missing_values_barplot.png",
            "Missing value görselleştirmesi bu ortamda yüklenemedi.",
        )
    with right:
        st.markdown(
            """
            <div class="vm-card"><h4>Structural missingness</h4><p>STD diagnosis time gibi alanlarda, STD tanısı olmayan hastada tanıdan bu yana geçen süre tanımsızdır.</p></div>
            <div class="vm-card"><h4>Unanswered questionnaire</h4><p>STD / hormonal / IUD bloklarında yanıtlanmayan bilgi, 0 ile aynı anlamda değildir.</p></div>
            <div class="vm-card"><h4>Flag-duration pairs</h4><p>IUD + IUD_years ve Hormonal + years çiftleri birlikte ele alınmıştır.</p></div>
            <div class="vm-card"><h4>Genuine numeric missingness</h4><p>Num_of_pregnancies ve First_sexual_intercourse gibi sütunlarda gerçek sayısal eksiklikler vardır.</p></div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="vm-warning">Her NaN aynı mekanizmayı temsil etmediği için global median veya global 0 fill kullanılmamıştır.</div>',
        unsafe_allow_html=True,
    )


def _distributions_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Hedef Değişken</div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        _show_asset(
            record_map,
            "eda_target_dagilimi_biopsy.png",
            "Hedef dağılım görselleştirmesi bu ortamda yüklenemedi.",
        )
    with right:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Biopsy dengesizliği</h4>
                <p>Biopsy sınıfı belirgin şekilde dengesizdir: <b>801 negatif</b>, <b>55 pozitif</b>, <b>%6.43 pozitif oranı</b>.</p>
                <p style="margin-top:0.35rem;">Bu nedenle accuracy tek başına model seçim metriği olarak kullanılmamıştır. PR-AUC primary, MCC ve Recall secondary değerlendirme metrikleridir.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="vm-section-title">Temel Sayısal Dağılımlar</div>', unsafe_allow_html=True)
    n1, n2 = st.columns([1.3, 1])
    with n1:
        _show_asset(
            record_map,
            "eda_numeric_histograms_panel.png",
            "Sayısal dağılım paneli bu ortamda yüklenemedi.",
        )
    with n2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Yorumlar</h4>
                <p>
                • Age<br/>
                • Num_of_pregnancies<br/>
                • Number_of_sexual_partners<br/>
                • First_sexual_intercourse<br/>
                • Smokes_years<br/>
                • Hormonal_Contraceptives_years<br/>
                • IUD_years
                </p>
                <p style="margin-top:0.4rem;">Dağılımlar özellikle imputasyon ve feature engineering kararları için incelendi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _correlation_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Feature İlişkileri</div>', unsafe_allow_html=True)
    left, right = st.columns([1.3, 1])
    with left:
        _show_asset(
            record_map,
            "eda_correlation_heatmap_full.png",
            "Korelasyon ısı haritası bu ortamda yüklenemedi.",
        )
    with right:
        _show_asset(
            record_map,
            "eda_high_correlation_warning.png",
            "Yüksek korelasyon özeti bu ortamda yüklenemedi.",
        )
        st.markdown(
            """
            <div class="vm-card">
                <h4>Öne çıkan ilişkiler</h4>
                <p>
                Smokes ↔ Smoking_status_Sigara_iciyor = <b>1.0000</b><br/>
                Age ↔ Sexual_activity_duration ≈ <b>0.9453</b><br/>
                Smokes_years ↔ Smoking_years_ratio ≈ <b>0.9541</b><br/>
                IUD ↔ IUD_years ≈ <b>0.7492</b><br/>
                std_has_diagnosis ↔ std_time_defined: yüksek ilişki
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="vm-warning">Yüksek korelasyon tek başına otomatik feature drop kriteri olarak kullanılmadı.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="vm-section-title">Biopsy Korelasyon Yorumu</div>', unsafe_allow_html=True)
    b1, b2 = st.columns([1.2, 1])
    with b1:
        _show_asset(
            record_map,
            "eda_correlation_with_biopsy.png",
            "Biopsy korelasyon görseli bu ortamda yüklenemedi.",
        )
    with b2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Correlation ≠ admissible predictor</h4>
                <p>Hinselmann, Schiller ve Citology sütunları Biopsy ile ilişki gösterse de predictor setine alınmadı.</p>
                <div class="vm-chip-row">
                    <span class="vm-chip">Leakage exclusion</span>
                    <span class="vm-chip">Biopsy</span>
                    <span class="vm-chip">Hinselmann</span>
                    <span class="vm-chip">Schiller</span>
                    <span class="vm-chip">Citology</span>
                </div>
                <p>Bu alanlar target/post-outcome leakage riski taşıyan tarama/test sonuçlarıdır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="vm-warning">
            <b>Redundancy was observed but not automatically removed.</b><br/>
            Smokes ile Smoking_status_Sigara_iciyor arasında perfect correlation gözlendi.
            Feature yalnızca korelasyon gerekçesiyle kaldırılmadı; değişiklik için kontrollü bir ablation gerekir.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _preprocessing_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Preprocessing Akışı</div>', unsafe_allow_html=True)
    steps = [
        "Raw Data",
        "Logical Consistency Filtering",
        "Domain-Aware Missingness Handling",
        "Feature Engineering",
        "Leakage Removal",
        "Fold-Safe Preprocessing",
        "Model-Ready Matrix",
    ]
    chunks = []
    for idx, step in enumerate(steps):
        chunks.append(f'<span class="vm-step">{step}</span>')
        if idx < len(steps) - 1:
            chunks.append('<span class="vm-arrow">→</span>')
    st.markdown(f'<div class="vm-stepper">{"".join(chunks)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="vm-section-title">Domain-Aware Imputation</div>', unsafe_allow_html=True)
    i1, i2 = st.columns(2)
    with i1:
        st.markdown(
            """
            <div class="vm-card">
                <h4>STD time</h4>
                <p>Semantic sentinel / diagnosis-aware handling uygulanır. Öğrenilen istatistikler yalnızca train fold üzerinde hesaplanır.</p>
            </div>
            <div class="vm-card">
                <h4>Smokes / Hormonal / IUD</h4>
                <p>Flag + companion duration mantığı korunur, answered indicator'lar explicit feature olarak tutulur.</p>
            </div>
            <div class="vm-card">
                <h4>Num_of_pregnancies</h4>
                <p>Age-bin median, gerekli durumda fallback median kullanılır; train fold dışına bilgi taşınmaz.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>First_sexual_intercourse</h4>
                <p>Train median ile imputasyon yapılır.</p>
            </div>
            <div class="vm-card">
                <h4>Number_of_sexual_partners</h4>
                <p>Train median ile imputasyon yapılır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _show_asset(
            record_map,
            "preprocessing_imputation_strategy_tablosu.png",
            "Imputasyon strateji özeti bu ortamda yüklenemedi.",
        )
    st.markdown(
        '<div class="vm-warning">Validation fold hiçbir imputasyon istatistiğini öğrenmez.</div>',
        unsafe_allow_html=True,
    )


def _feature_engineering_tab(record_map: dict[str, dict]) -> None:
    st.markdown('<div class="vm-section-title">Feature Engineering</div>', unsafe_allow_html=True)
    st.markdown('<span class="vm-badge">12 engineered features</span>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            """
            <div class="vm-card">
                <h4>A. STD Semantics</h4>
                <div class="vm-chip-row">
                    <span class="vm-chip">std_section_answered</span>
                    <span class="vm-chip">std_has_diagnosis</span>
                    <span class="vm-chip">std_time_defined</span>
                    <span class="vm-chip">std_recent</span>
                    <span class="vm-chip">std_duration</span>
                </div>
                <p>STD bloğundaki anlamsal boşlukları model için explicit hale getirir.</p>
            </div>
            <div class="vm-card">
                <h4>B. Missingness Indicators</h4>
                <div class="vm-chip-row">
                    <span class="vm-chip">smokes_answered</span>
                    <span class="vm-chip">hormonal_answered</span>
                    <span class="vm-chip">iud_answered</span>
                </div>
                <p>Raw missingness patternlerini model için okunur sinyallere dönüştürür.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>C. Sexual History</h4>
                <div class="vm-chip-row">
                    <span class="vm-chip">Sexual_activity_duration</span>
                    <span class="vm-chip">Early_sexual_debut_flag</span>
                </div>
                <p>Cinsel geçmişi yaş bağlamında daha açıklayıcı bir forma getirir.</p>
            </div>
            <div class="vm-card">
                <h4>D. Smoking</h4>
                <div class="vm-chip-row">
                    <span class="vm-chip">Smoking_years_ratio</span>
                    <span class="vm-chip">smoking status encoding</span>
                </div>
                <p>Sigara davranışının yoğunluk ve süre etkisini ayrıştırır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    _show_asset(
        record_map,
        "preprocessing_feature_engineering_ozeti.png",
        "Feature engineering görsel özeti bu ortamda yüklenemedi.",
    )

    st.markdown('<div class="vm-section-title">Final Feature Yapısı</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            <div class="vm-card"><h4>Demographic</h4><p>Yaş ve temel demografik taban değişkenleri.</p></div>
            <div class="vm-card"><h4>Sexual history</h4><p>Partner sayısı, başlangıç yaşı ve türetilmiş süre değişkenleri.</p></div>
            <div class="vm-card"><h4>Smoking</h4><p>Flag, süre, yoğunluk ve encoding bileşenleri.</p></div>
            <div class="vm-card"><h4>Hormonal / IUD</h4><p>Kullanım var/yok, kullanım süresi ve missingness işaretleri.</p></div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="vm-card"><h4>STD</h4><p>STD semantik bloğu ve ilgili açıklayıcı türetimler.</p></div>
            <div class="vm-card"><h4>Dx</h4><p>Primary senaryoda Dx, Dx:Cancer, Dx:CIN, Dx:HPV korunur.</p></div>
            <div class="vm-card"><h4>Missingness indicators</h4><p>Yanıtlanma/yanıtlanmama bilgisini explicit olarak taşır.</p></div>
            <div class="vm-card"><h4>Engineered features</h4><p>Toplam candidate matrisi: 41 feature.</p></div>
            """,
            unsafe_allow_html=True,
        )
        _show_asset(
            record_map,
            "preprocessing_final_feature_groups_tablosu.png",
            "Feature group detay tablosu bu ortamda yüklenemedi.",
        )


def _leakage_tab() -> None:
    st.markdown('<div class="vm-section-title">Leakage Kontrolü</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vm-card">
            <h4>Predictor boundary</h4>
            <div class="vm-chip-row">
                <span class="vm-flag-red">Excluded from predictor set</span>
                <span class="vm-chip">Biopsy</span>
                <span class="vm-chip">Hinselmann</span>
                <span class="vm-chip">Schiller</span>
                <span class="vm-chip">Citology</span>
            </div>
            <div class="vm-chip-row">
                <span class="vm-flag-purple">Included in primary scenario</span>
                <span class="vm-chip">Dx</span>
                <span class="vm-chip">Dx:Cancer</span>
                <span class="vm-chip">Dx:CIN</span>
                <span class="vm-chip">Dx:HPV</span>
            </div>
            <p style="margin-top:0.35rem;">Primary senaryo Dx Included olarak korunmuştur. Dx Excluded ayrı bir ablation/sensitivity analysis'tir.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _limitations_tab() -> None:
    st.markdown('<div class="vm-section-title">Modelleme Protokolü</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Protokol</h4>
                <p>
                Target: <b>Biopsy</b><br/>
                Positive class: <b>1</b><br/>
                Validation: <b>5×5 RepeatedStratifiedKFold</b><br/>
                Primary metric: <b>PR-AUC</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="vm-card">
                <h4>Secondary Metrics</h4>
                <p>MCC · Recall · Specificity · Precision · F1 · ROC-AUC · Balanced Accuracy · Accuracy</p>
                <p style="margin-top:0.35rem;">Class imbalance için class weighting / mevcut cost-sensitive strateji korunmuştur. SMOTE ve ADASYN kullanılmamıştır.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="vm-warning">
            <b>Neden PR-AUC?</b><br/>
            Biopsy pozitif sınıfı yalnızca 55/856 (%6.43) oranındadır.
            Accuracy negatif sınıf baskınlığı nedeniyle yanıltıcı olabilir.
            PR-AUC, pozitif sınıf için precision–recall trade-off'unu değerlendirerek model seçiminde daha uygun bir ana metriktir.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="vm-section-title">Yöntem / Sınırlılıklar</div>', unsafe_allow_html=True)
    l1, l2 = st.columns(2)
    with l1:
        st.markdown(
            """
            <div class="vm-dual-list">
                <h4>Yöntem</h4>
                <ul>
                    <li>logical filtering</li>
                    <li>domain-aware missingness</li>
                    <li>feature engineering</li>
                    <li>fold-safe preprocessing</li>
                    <li>leakage boundary</li>
                    <li>repeated CV</li>
                    <li>cost-sensitive learning</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with l2:
        st.markdown(
            """
            <div class="vm-dual-list">
                <h4>Sınırlılıklar</h4>
                <ul>
                    <li>küçük dataset</li>
                    <li>yalnız 55 Biopsy positive</li>
                    <li>external untouched holdout yok</li>
                    <li>repeated-CV fold observations fully independent değildir</li>
                    <li>current HPV infection measure yok</li>
                    <li>dataset retrospective risk-factor table</li>
                    <li>SHAP/coefficient association ≠ causality</li>
                    <li>clinical deployment iddiası yok</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

def render(_: dict) -> None:
    _inject_page_styles()
    record_map = _build_record_map()

    st.markdown('<h2 class="vm-title">Veri &amp; Yöntem</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="vm-subtitle">UCI Cervical Cancer Risk Factors · Biopsy Prediction Pipeline</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="vm-info-strip">858 ham kayıt, mantıksal kalite filtresi sonrası 856 gözlem ile analiz edilmiştir.</div>',
        unsafe_allow_html=True,
    )

    r1 = st.columns(4)
    with r1[0]:
        _stat_card("Ham veri", "858 kayıt")
    with r1[1]:
        _stat_card("Final veri", "856 kayıt")
    with r1[2]:
        _stat_card("Biopsy pozitif", "55")
    with r1[3]:
        _stat_card("Biopsy negatif", "801")

    r2 = st.columns(4)
    with r2[0]:
        _stat_card("Feature count", "41")
    with r2[1]:
        _stat_card("Positive ratio", "6.43%")
    with r2[2]:
        _stat_card("Primary scenario", "Dx Included")
    with r2[3]:
        _stat_card("Validation", "5×5 RSKF")

    tabs = st.tabs(
        [
            "Genel Veri",
            "Eksik Değerler",
            "Dağılımlar",
            "Korelasyon",
            "Preprocessing",
            "Feature Engineering",
            "Leakage",
            "Sınırlılıklar",
        ]
    )
    with tabs[0]:
        _overview_tab(record_map)
    with tabs[1]:
        _missingness_tab(record_map)
    with tabs[2]:
        _distributions_tab(record_map)
    with tabs[3]:
        _correlation_tab(record_map)
    with tabs[4]:
        _preprocessing_tab(record_map)
    with tabs[5]:
        _feature_engineering_tab(record_map)
    with tabs[6]:
        _leakage_tab()
    with tabs[7]:
        _limitations_tab()
