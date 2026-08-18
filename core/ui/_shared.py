"""
Small helpers used by more than one core.ui submodule (navigation state,
language lookup, item label lookup, per-item widget keys). Not part of the
public core.ui interface; imported internally by navigation.py, inputs.py,
tables.py, and results.py.
"""
import streamlit as st


def _nav(page, suite=None, item=None):
    st.session_state.page = page
    st.session_state.current_suite = suite
    st.session_state.current_item = item
    st.rerun()


def _lang():
    return st.session_state.get("lang", "en")


def _item_name(item, lang):
    return item.get("name_fr", item["name"]) if lang == "fr" else item["name"]


def _item_desc(item, lang):
    if lang == "fr":
        return item.get("desc_fr", item.get("desc_en", ""))
    return item.get("desc_en", "")


def _state_key(item_id, name):
    return f"entry__{item_id}__{name}"
