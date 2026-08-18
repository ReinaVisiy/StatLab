"""Data-entry table widgets: interactive row-building input, CSV ingestion,
and the read-back helpers results.py uses to show what was entered."""
import pandas as pd
import streamlit as st

from i18n.translations import t
from core.ui._shared import _state_key

def _numeric_table(item_id, name, columns, min_rows=0, lang="en"):
    """Interactive table-building input: one field per column plus an
    Enter/Add action appends a confirmed row. The table itself is a
    read-only st.dataframe, so a stray click or keystroke can't silently
    change a value; editing a row means selecting it from a dropdown,
    which loads its values into a small edit form (select-then-save,
    not an always-live grid). Per-row delete and clear-all remain.

    Row creation goes through a small st.form instead of st.data_editor's
    own dynamic add-row flow because that flow may not commit a freshly
    added row into the returned dataframe until a second edit round-trip.
    A form's submit-on-Enter is a single, reliable rerun, so new rows
    always appear on the first try.

    min_rows is only for positional tables, where row i has a fixed
    meaning (e.g. "Factor A level i") set by a row-count input elsewhere
    on the page and read back with df.head(n_rows); there the pre-sized
    rows are the point. Accumulating tables (the default, min_rows=0)
    start empty, since pre-seeded blank rows would just sit above the
    entries a person adds.
    """
    key = _state_key(item_id, f"table_{name}")
    if key not in st.session_state:
        st.session_state[key] = pd.DataFrame({c: [None] * min_rows for c in columns})

    edit_idx_key = _state_key(item_id, f"editidx_{name}")

    c1, c2 = st.columns([4, 1])
    with c1:
        csv_file = st.file_uploader(t("upload_csv_for", lang).format(name=name), type="csv", key=_state_key(item_id, f"csv_{name}"))
    with c2:
        st.write("")
        if st.button(t("clear_all", lang), key=_state_key(item_id, f"clear_{name}"), width="stretch"):
            st.session_state[key] = pd.DataFrame({c: [None] * min_rows for c in columns})
            st.session_state.pop(edit_idx_key, None)
            st.rerun()
    if csv_file is not None:
        try:
            st.session_state[key] = pd.read_csv(csv_file)
            st.session_state.pop(edit_idx_key, None)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    # --- Add-a-row form: one field per column, Enter or the Add button
    # reliably appends a single new row in one rerun. ---
    form_key = _state_key(item_id, f"addrow_{name}")
    with st.form(key=form_key, clear_on_submit=True, border=True):
        input_cols = st.columns(len(columns) + 1)
        new_vals = {}
        for i, c in enumerate(columns):
            with input_cols[i]:
                new_vals[c] = st.text_input(c, key=f"{form_key}__val_{c}")
        with input_cols[-1]:
            st.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button(f"➕ {t('add_row_label', lang)}", width="stretch")

    if submitted and any(str(v).strip() != "" for v in new_vals.values()):
        new_row = pd.DataFrame([{c: (new_vals[c] if str(new_vals[c]).strip() != "" else None) for c in columns}])
        st.session_state[key] = pd.concat([st.session_state[key], new_row], ignore_index=True)
        st.rerun()

    current = st.session_state[key]
    if current.empty:
        st.caption(t("no_rows_yet", lang))
        return current

    # --- Read-only display: cells can't be changed by clicking/typing here. ---
    st.dataframe(current, width="stretch", hide_index=True)

    # --- Select-to-edit: pick a row, its values load into the form below. ---
    row_options = list(current.index)
    if st.session_state.get(edit_idx_key) not in row_options:
        st.session_state[edit_idx_key] = row_options[0]

    def _row_label(i):
        vals = current.loc[i]
        preview = ", ".join(str(vals[c]) if pd.notna(vals[c]) else "—" for c in columns)
        return f"{t('row_label', lang)} {i + 1}: {preview}"

    sel_col, del_col = st.columns([3, 1])
    with sel_col:
        selected = st.selectbox(t("select_row_to_edit", lang), options=row_options,
                                 format_func=_row_label, key=edit_idx_key)
    with del_col:
        st.write("")
        if st.button(f"🗑️ {t('delete_row_label', lang)}", key=_state_key(item_id, f"delrow_{name}"), width="stretch"):
            st.session_state[key] = current.drop(index=selected).reset_index(drop=True)
            st.session_state.pop(edit_idx_key, None)
            st.rerun()

    edit_form_key = _state_key(item_id, f"editrow_{name}")
    with st.form(key=edit_form_key, border=True):
        edit_cols = st.columns(len(columns) + 1)
        edit_vals = {}
        for i, c in enumerate(columns):
            with edit_cols[i]:
                cur_val = current.loc[selected, c]
                default_str = "" if pd.isna(cur_val) else str(cur_val)
                edit_vals[c] = st.text_input(c, value=default_str, key=f"{edit_form_key}__{c}__{selected}")
        with edit_cols[-1]:
            st.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)
            saved = st.form_submit_button(f"💾 {t('save_row_label', lang)}", width="stretch")

    if saved:
        for c in columns:
            st.session_state[key].loc[selected, c] = edit_vals[c] if str(edit_vals[c]).strip() != "" else None
        st.rerun()

    return st.session_state[key]


def _collect_input_tables(item_id):
    """Generic snapshot of every editable table currently held for this item,
    keyed by table name (e.g. 'data', 'edges'): used to render the
    'Data Entered' section on the results page without every entry-type
    branch needing to remember to save its own snapshot."""
    prefix = _state_key(item_id, "table_")
    return {k[len(prefix):]: v for k, v in st.session_state.items()
            if k.startswith(prefix) and isinstance(v, pd.DataFrame) and not v.empty}


def _collect_settings_used(item_id, lang="en"):
    """Generic snapshot of the significance level / tail direction / mode
    toggle for this item, read back from the widget state that
    _alpha_tail_inputs already populates: no per-branch bookkeeping needed."""
    settings = {}
    alpha_val = st.session_state.get(_state_key(item_id, "alpha"))
    if alpha_val is not None:
        settings[t("significance_level_short", lang)] = alpha_val
    tail_val = st.session_state.get(_state_key(item_id, "tail"))
    if tail_val is not None:
        settings[t("tail_direction_short", lang)] = tail_val
    mode_val = st.session_state.get(_state_key(item_id, "mode"))
    if mode_val is not None:
        settings[t("input_mode_label", lang)] = mode_val
    return settings


def _col_to_array(series):
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    return arr
