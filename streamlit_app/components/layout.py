from __future__ import annotations

import unicodedata

import streamlit as st


TR_NORMALIZE_MAP = str.maketrans(
    {
        "ı": "i",
        "İ": "i",
        "ş": "s",
        "Ş": "s",
        "ğ": "g",
        "Ğ": "g",
        "ü": "u",
        "Ü": "u",
        "ö": "o",
        "Ö": "o",
        "ç": "c",
        "Ç": "c",
    }
)


def _normalize_search_text(text: str) -> str:
    lowered = (text or "").strip().lower().translate(TR_NORMALIZE_MAP)
    normalized = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _search_items(query: str, search_items: list[dict]) -> list[dict]:
    normalized_query = _normalize_search_text(query)
    if not normalized_query:
        return []
    matches: list[dict] = []
    for item in search_items:
        haystack = " ".join(
            [
                item.get("title", ""),
                item.get("page", ""),
                item.get("description", ""),
                " ".join(item.get("keywords", [])),
            ]
        )
        if normalized_query in _normalize_search_text(haystack):
            matches.append(item)
    return matches[:8]


def render_top_bar(search_placeholder: str, search_items: list[dict]) -> dict | None:
    left_col, center_col, right_col = st.columns([1.0, 1.45, 0.7], vertical_alignment="center")

    with left_col:
        st.markdown(
            """
            <div class="brand-wrap">
                <div class="brand-orb"></div>
                <div class="brand-title">Servikal Tarama</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with center_col:
        query = st.text_input(
            "Uygulama araması",
            key="topbar_search_query",
            placeholder=search_placeholder,
            label_visibility="collapsed",
        )
        matches = _search_items(query, search_items)
        if query.strip():
            st.markdown('<div class="topbar-search-results">', unsafe_allow_html=True)
            if matches:
                for idx, result in enumerate(matches):
                    page_label = result.get("page_label", result["page"])
                    st.markdown(
                        (
                            '<div class="search-hit-meta">'
                            f'<div class="search-hit-title">{result["title"]}</div>'
                            f'<div class="search-hit-page">{page_label}</div>'
                            f'<div class="search-hit-desc">{result["description"]}</div>'
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Aç",
                        key=f"search_result_open_{idx}_{result['title']}",
                        use_container_width=True,
                    ):
                        return {"page": result["page"], "section": result.get("section")}
            else:
                st.markdown('<div class="search-no-result">Sonuç bulunamadı</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown(
            """
            <div class="topbar-actions">
                <div class="icon-btn">⌕</div>
                <div class="icon-btn">i</div>
                <div class="icon-btn">⋯</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return None


def render_global_footer() -> None:
    st.markdown(
        """
        <div class="global-footer">
            Research / educational use only — not a clinical diagnostic or decision-support tool.
        </div>
        """,
        unsafe_allow_html=True,
    )
