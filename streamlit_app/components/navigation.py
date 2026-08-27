from __future__ import annotations

import streamlit as st

PAGE_PANEL = "panel"
PAGE_PREDICTION = "prediction"
PAGE_COMPARISON = "comparison"
PAGE_EXPLAINABILITY = "explainability"
PAGE_DATA_METHODS = "data_methods"
PAGE_OPTIMIZATION = "optimization"

NAV_ITEMS = [
    (PAGE_PANEL, "Panel", "◉"),
    (PAGE_PREDICTION, "Model Testi", "◌"),
    (PAGE_COMPARISON, "Karşılaştırma", "◍"),
    (PAGE_EXPLAINABILITY, "Açıklanabilirlik", "◎"),
    (PAGE_DATA_METHODS, "Veri & Yöntem", "◈"),
    (PAGE_OPTIMIZATION, "Optimizasyon", "◐"),
]
VALID_PAGES = {item[0] for item in NAV_ITEMS}
PAGE_LABELS = {item[0]: item[1] for item in NAV_ITEMS}


def ensure_active_page(default_page: str = PAGE_PANEL) -> str:
    candidate = st.session_state.get("active_page", default_page)
    if candidate not in VALID_PAGES:
        candidate = default_page
    st.session_state["active_page"] = candidate
    return candidate


def navigate_to(page_key: str, *, rerun: bool = True) -> None:
    if page_key not in VALID_PAGES:
        return
    if st.session_state.get("active_page") == page_key:
        return
    st.session_state["active_page"] = page_key
    st.session_state["_scroll_to_top"] = True
    if rerun:
        st.rerun()


def render_bottom_nav(active_page: str) -> None:
    st.markdown('<div class="bottom-nav-streamlit">', unsafe_allow_html=True)
    columns = st.columns(len(NAV_ITEMS))
    for idx, (page_key, label, icon) in enumerate(NAV_ITEMS):
        with columns[idx]:
            is_active = page_key == active_page
            if st.button(
                f"{icon} {label}",
                key=f"bottom_nav_{page_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                navigate_to(page_key)
    st.markdown("</div>", unsafe_allow_html=True)
