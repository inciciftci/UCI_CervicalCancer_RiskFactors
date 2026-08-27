from __future__ import annotations

import streamlit as st


def hero(title: str, subtitle: str, details: list[str]) -> None:
    detail_html = "".join(f"<li>{item}</li>" for item in details)
    st.markdown(
        f"""
        <div class="hero-card">
            <p class="hero-title">{title}</p>
            <p class="hero-sub">{subtitle}</p>
            <ul style="margin:0.45rem 0 0 1rem;padding:0;color:#efe8ff;">
                {detail_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mini_kpi(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="mini-kpi">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="dashboard-card">
            <h4 style="margin:0 0 0.45rem 0;color:#3A2761;">{title}</h4>
            <p style="margin:0;color:#5F4B83;">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def soft_fallback(text: str = "Output unavailable") -> None:
    st.markdown(f'<div class="soft-note">{text}</div>', unsafe_allow_html=True)


def render_panel_hero(pr_auc: float, recall: float, mcc: float, accuracy: float) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-head">
                <div>
                    <div class="hero-label">Final Model</div>
                    <div class="hero-sub">Biopsy · Dx Included</div>
                </div>
                <div class="hero-decos"><span></span><span></span><span></span></div>
            </div>
            <div class="radial-wrap">
                <div class="radial" style="--p:{pr_auc * 100:.2f};">
                    <div class="radial-core">
                        <div class="radial-value">{pr_auc:.3f}</div>
                        <div class="radial-label">PR-AUC</div>
                    </div>
                </div>
            </div>
            <div class="hero-caption">Primary metric · 5×5 repeated CV</div>
            <div class="hero-metrics">
                <div class="hero-metric"><span>Recall</span><b>{recall * 100:.2f}%</b></div>
                <div class="hero-metric"><span>MCC</span><b>{mcc:.4f}</b></div>
                <div class="hero-metric"><span>Accuracy</span><b>{accuracy * 100:.2f}%</b></div>
            </div>
            <div class="hero-note">Class imbalance nedeniyle PR-AUC primary metric olarak kullanıldı.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_card() -> None:
    st.markdown(
        """
        <div class="surface-card">
            <p class="card-title">Model</p>
            <p class="card-sub">13 aday karşılaştırıldı</p>
            <div class="model-name">LogReg-L2</div>
            <div class="chip-row">
                <span class="chip">L2</span>
                <span class="chip">C = 0.01</span>
            </div>
            <div class="small-note">Primary candidate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_optimization_card() -> None:
    st.markdown(
        """
        <div class="surface-card">
            <p class="card-title">Optimizasyon</p>
            <p class="card-sub">Primary metric sonucu</p>
            <div class="bar-list">
                <div class="bar-row">
                    <span>Untuned</span>
                    <div class="bar-track"><div class="bar-fill" style="width:100%;"></div></div>
                    <span>0.1840</span>
                </div>
                <div class="bar-row">
                    <span>Optuna</span>
                    <div class="bar-track"><div class="bar-fill" style="width:95.54%;opacity:.82;"></div></div>
                    <span>0.1758</span>
                </div>
                <div class="bar-row">
                    <span>FLAML</span>
                    <div class="bar-track"><div class="bar-fill" style="width:71.68%;opacity:.62;"></div></div>
                    <span>0.1319</span>
                </div>
            </div>
            <div class="small-note">Original configuration retained</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_identity_card(rows: int, positives: int, feature_count: int, cv_text: str) -> None:
    st.markdown(
        f"""
        <div class="surface-card">
            <p class="card-title">{rows} kayıt</p>
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="k">Pozitif</div>
                    <div class="v">{positives} · %6.43</div>
                </div>
                <div class="kpi-box">
                    <div class="k">Özellik</div>
                    <div class="v">{feature_count} sütun</div>
                </div>
                <div class="kpi-box">
                    <div class="k">Doğrulama</div>
                    <div class="v">{cv_text}</div>
                </div>
                <div class="kpi-box">
                    <div class="k">Kaynak</div>
                    <div class="v">UCI · id 383</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_stack(metrics: dict) -> None:
    st.markdown(
        f"""
        <div class="surface-card">
            <div class="segment-tabs">
                <span class="segment-tab active">Performans</span>
                <span class="segment-tab">Karar</span>
                <span class="segment-tab">Model</span>
            </div>
            <div class="metric-list">
                <div class="metric-row">
                    <div><div class="metric-name">PR-AUC</div></div>
                    <div>
                        <div class="metric-value">{metrics['PR_AUC_Mean']:.4f}</div>
                        <div class="metric-desc">Primary metric</div>
                    </div>
                </div>
                <div class="metric-row">
                    <div><div class="metric-name">Recall</div></div>
                    <div>
                        <div class="metric-value">{metrics['Recall_Mean'] * 100:.2f}%</div>
                        <div class="metric-desc">Positive-class sensitivity</div>
                    </div>
                </div>
                <div class="metric-row">
                    <div><div class="metric-name">Specificity</div></div>
                    <div><div class="metric-value">{metrics['Specificity_Mean'] * 100:.2f}%</div></div>
                </div>
                <div class="metric-row">
                    <div><div class="metric-name">MCC</div></div>
                    <div><div class="metric-value">{metrics['MCC_Mean']:.4f}</div></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_imbalance_card(positives: int, negatives: int, ratio_pct: float) -> None:
    total_dots = 150
    pos_dots = max(1, round(total_dots * (positives / max(1, positives + negatives))))
    dots = "".join('<span class="dot pos"></span>' if idx < pos_dots else '<span class="dot"></span>' for idx in range(total_dots))
    st.markdown(
        f"""
        <div class="surface-card">
            <p class="card-title">Target dağılımı</p>
            <p class="card-sub">{positives} pozitif · %{ratio_pct:.2f}</p>
            <div class="bar-list">
                <div class="bar-row"><span>Biopsy −</span><span></span><span>{negatives}</span></div>
                <div class="bar-row"><span>Biopsy +</span><span></span><span>{positives}</span></div>
            </div>
            <div class="dots-grid">{dots}</div>
            <div class="imbalance-note">Accuracy tek başına model seçimi için kullanılmadı.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_selection_message() -> None:
    st.markdown(
        """
        <div class="selection-card">
            <p class="card-title">Neden LogReg-L2?</p>
            <p class="card-sub">
                ExtraTrees ile PR-AUC/MCC açısından açık üstünlük görülmedi. LogReg-L2 daha yüksek recall
                ve daha güçlü açıklanabilirlik nedeniyle primary model olarak korundu.
            </p>
            <p class="small-note">Optuna PR-AUC: 0.1758 · FLAML PR-AUC: 0.1319</p>
            <div class="status-row">
                <span class="status-chip">✓ Nested Optuna tested</span>
                <span class="status-chip">✓ FLAML tested</span>
                <span class="status-chip">✓ SHAP completed</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_panel_footer() -> None:
    st.markdown(
        """
        <div class="panel-footer">
            UCI Cervical Cancer Risk Factors · 858 ham kayıt · Ön işleme sonrası 856 kayıt
        </div>
        """,
        unsafe_allow_html=True,
    )
