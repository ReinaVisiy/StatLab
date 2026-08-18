"""Home (Level 1) and Suite (Level 2) page rendering."""
import streamlit as st

from core.helpers import PRIMARY
from core.registry import SUITES
from i18n.translations import t
from core.ui._shared import _nav, _lang, _item_name, _item_desc


def render_home():
    lang = _lang()
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {PRIMARY}, #3B5A75); padding: 40px 30px; border-radius: 12px; margin-bottom: 24px;">
        <h1 style="color: white; margin: 0; font-size: 2.4rem;">📊 {t('app_title', lang)}</h1>
        <p style="color: #E2E8F0; margin: 8px 0 0 0; font-size: 1.1rem;">{t('app_subtitle', lang)}</p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(3)
    for idx, (suite_key, suite) in enumerate(SUITES.items()):
        with cols[idx % 3]:
            title = suite["title_en"] if lang == "en" else suite["title_fr"]
            desc = suite["desc_en"] if lang == "en" else suite["desc_fr"]
            st.markdown(f"""
            <div class="stat-card">
                <h3 style="margin-top:0;">{suite['icon']} {title}</h3>
                <p class="card-desc" style="font-size:0.9rem;">{desc}</p>
                <p class="card-meta" style="font-size:0.8rem;">{len(suite['items'])} tools</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"{t('open_prefix', lang)} {title} →", key=f"home_open_{suite_key}", width="stretch"):
                _nav("suite", suite=suite_key)


def render_suite(suite_key):
    lang = _lang()
    suite = SUITES[suite_key]
    title = suite["title_en"] if lang == "en" else suite["title_fr"]

    if st.button("← " + t("nav_home", lang)):
        _nav("home")

    st.markdown(f"## {suite['icon']} {title}")
    query = st.text_input(t("search_placeholder", lang), key=f"search_{suite_key}")

    items = suite["items"]
    if query:
        q = query.lower()
        items = [it for it in items if q in it["name"].lower() or q in it.get("desc_en", "").lower()
                 or q in it.get("name_fr", "").lower() or q in it.get("desc_fr", "").lower()]

    for item in items:
        with st.container():
            st.markdown(f"""
            <div class="stat-card">
                <h4 style="margin-top:0;">{_item_name(item, lang)}</h4>
                <p class="card-desc" style="font-size:0.9rem;">{_item_desc(item, lang)}</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button(t("how_it_works", lang), key=f"open_{suite_key}_{item['id']}"):
                _nav("detail", suite=suite_key, item=item["id"])

    if not items:
        st.info(t("no_matching_tools", lang))
