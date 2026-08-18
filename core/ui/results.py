"""Results page: hypotheses, statistics, plots, tables, and export
(CSV/PNG/PDF) rendering for a computed result."""
import pandas as pd
import streamlit as st

from core.helpers import (
    render_decision_box_html, render_step_cards, create_distribution_plot,
    create_hypothesis_test_plot, format_p_value, download_df_button,
    create_lorenz_chart, create_boxplot_chart, create_scatter_chart,
    create_regression_plot, create_residuals_plot, create_fitted_vs_actual_plot,
)
from core.report_pdf import build_pdf_report
from core.registry import get_item, NOTATION_SYMBOLS
from i18n.translations import t
from core.ui._shared import _nav, _lang, _item_name
from core.ui.tables import _collect_input_tables, _collect_settings_used

def _render_dict_readable(d: dict, key_prefix: str = "", lang: str = "en"):
    """Renders a dict without falling back to a raw JSON tree. A dict whose
    values are themselves dicts (e.g. a correlation matrix) becomes a table;
    a flat dict becomes readable '**Label:** value' lines."""
    if not d:
        return
    is_matrix = all(isinstance(v, dict) for v in d.values())
    if is_matrix:
        st.dataframe(pd.DataFrame(d), width="stretch")
        return
    for k, v in d.items():
        label = k.replace("_", " ").title()
        if isinstance(v, dict):
            st.markdown(f"**{label}:**")
            _render_dict_readable(v, lang=lang)
        elif isinstance(v, float):
            st.write(f"**{label}:** {v:.6f}")
        elif isinstance(v, (list, tuple)):
            st.write(f"**{label}:** {', '.join(str(x) for x in v)}")
        else:
            st.write(f"**{label}:** {v}")

def render_results(suite_key, item_id):
    lang = _lang()
    item = get_item(suite_key, item_id)
    result = st.session_state.get(f"result__{item_id}")

    if st.button(t("back_to_edit", lang)):
        _nav("detail", suite=suite_key, item=item_id)

    st.markdown(f"## {t('results_title', lang)}: {_item_name(item, lang)}")

    if result is None:
        st.info(t("no_result_yet", lang))
        return

    if item["entry"] == "DISTRIBUTION":
        law_params = st.session_state.get(f"lawparams__{item_id}", {})
        symbol = NOTATION_SYMBOLS.get(item_id, _item_name(item, lang))
        if item_id == "standard_normal":
            notation = "X ~ N(0, 1)"
        elif law_params:
            param_str = ", ".join(f"{k}={v}" for k, v in law_params.items())
            notation = f"X ~ {symbol}({param_str})"
        else:
            notation = f"X ~ {symbol}"
        st.markdown(
            f"<div style='font-size:2.6rem; font-weight:700; margin:0.5rem 0 1rem 0;'>{notation}</div>",
            unsafe_allow_html=True,
        )
        if result.get("solved_parameter"):
            sp = result["solved_parameter"]
            st.success(f"**{sp['label']}** → **{sp['name']} = {sp['value_str']}**")

    if result.get("error"):
        st.error(result.get("message", t("generic_error", lang)))
        with st.expander(t("steps_title", lang)):
            for s in result.get("steps", []):
                st.write(s)
        return

    # --- 1. Data entered ---
    input_tables = _collect_input_tables(item_id)
    if input_tables:
        with st.expander(t("data_entered_expander", lang), expanded=False):
            for name, df in input_tables.items():
                st.caption(name)
                st.dataframe(df, width="stretch")
                safe_name = "".join(c if c.isalnum() else "_" for c in name)
                download_df_button(df, key=f"csv_input_{item_id}_{safe_name}", lang=lang,
                                    filename=f"{item_id}_{safe_name}.csv")

    # --- 2. Descriptive summary of the data entered ---
    numeric_summary = {}
    for name, df in input_tables.items():
        for col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(arr) > 0:
                numeric_summary[f"{name}.{col}"] = {
                    "n": int(len(arr)), "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)) if len(arr) > 1 else float("nan"),
                }
    if numeric_summary:
        with st.expander(f"📊 {t('descriptive_summary_title', lang)}", expanded=False):
            summary_df = pd.DataFrame(numeric_summary).T
            st.dataframe(summary_df, width="stretch")
            download_df_button(summary_df.reset_index(), key=f"csv_summary_{item_id}", lang=lang,
                                filename=f"{item_id}_summary.csv")

    # --- 3. Significance level, tail type, and other settings used ---
    settings_used = _collect_settings_used(item_id, lang=lang)
    if settings_used:
        st.caption(" | ".join(f"**{k}:** {v}" for k, v in settings_used.items()))

    # --- Hypotheses ---
    if "hypotheses" in result:
        st.markdown(f"### {t('hypotheses_title', lang)}")
        h = result["hypotheses"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{t('null_hypothesis', lang)}**")
            st.write(h.get("h0_text", h.get("h0", h)) if isinstance(h, dict) else h)
        with c2:
            st.markdown(f"**{t('alt_hypothesis', lang)}**")
            st.write(h.get("h1_text", h.get("h1", "")) if isinstance(h, dict) else "")

    # --- Assumptions ---
    if result.get("assumptions"):
        with st.expander(t("assumption_checks_title", lang)):
            _render_dict_readable(result["assumptions"], lang=lang)

    # --- 5-9. Standard Error / Statistic / P-Value / Critical Value / Comparison boxes ---
    se_val = result.get("sample_stats", {}).get("se") if isinstance(result.get("sample_stats"), dict) else None
    box_items = []
    if se_val is not None:
        box_items.append(("Standard Error", f"{se_val:.6f}"))
    if result.get("statistic") is not None:
        box_items.append((t("statistic", lang), f"{result['statistic']:.4f}"))
    if result.get("p_value") is not None:
        box_items.append((t("p_value", lang), format_p_value(result["p_value"])))
    if result.get("critical_value") is not None:
        box_items.append((t("critical_value", lang), f"{result['critical_value']:.4f}"))
    if result.get("result") is not None and isinstance(result["result"], (int, float)):
        box_items.append(("Result", f"{result['result']:.6f}"))
    if box_items:
        cols = st.columns(len(box_items))
        for c, (label, val) in zip(cols, box_items):
            c.metric(label, val)

    if result.get("statistic") is not None and result.get("critical_value") is not None:
        stat, crit = result["statistic"], result["critical_value"]
        comparison = f"|{stat:.4f}| > {crit:.4f}" if abs(stat) > crit else f"|{stat:.4f}| \u2264 {crit:.4f}"
        st.info(f"**Statistic vs. Critical Value:** {comparison}")

    # --- 10. Decision box ---
    if "decision" in result:
        st.markdown(render_decision_box_html(result["decision"], _item_name(item, lang), lang), unsafe_allow_html=True)
        if result.get("conclusion"):
            st.write(result["conclusion"])

    # --- 10b. Per-factor decision boxes (e.g. Two-Way ANOVA: Factor A / B / interaction) ---
    for sub_key in ("interaction_result", "factor_a_result", "factor_b_result"):
        sub = result.get(sub_key)
        if not isinstance(sub, dict) or "decision" not in sub:
            continue
        st.markdown(f"#### {sub.get('label', sub_key)}")
        sub_h = sub.get("hypotheses")
        if isinstance(sub_h, dict):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{t('null_hypothesis', lang)}**")
                st.write(sub_h.get("h0_text", ""))
            with c2:
                st.markdown(f"**{t('alt_hypothesis', lang)}**")
                st.write(sub_h.get("h1_text", ""))
        st.markdown(render_decision_box_html(sub["decision"], sub.get("label", ""), lang), unsafe_allow_html=True)
        if sub.get("conclusion"):
            st.write(sub["conclusion"])

    # --- Properties (for laws) ---
    _property_label_keys = {"mean", "variance", "std_dev", "mode", "median", "skewness", "kurtosis"}
    if result.get("properties"):
        st.markdown(f"### {t('properties_title', lang)}")
        props = result["properties"]
        cols = st.columns(min(4, len(props)))
        for i, (k, v) in enumerate(props.items()):
            label = t(k, lang) if k in _property_label_keys else k.replace("_", " ").title()
            cols[i % len(cols)].metric(label, f"{v:.4f}" if isinstance(v, (int, float)) else str(v))

        if result.get("formula_latex") or result.get("formula_cdf_latex"):
            is_discrete = suite_key == "discrete"
            pmf_pdf_label = t("pmf_prefix", lang) if is_discrete else t("pdf_prefix", lang)
            fcol1, fcol2 = st.columns(2)
            with fcol1:
                if result.get("formula_latex"):
                    st.markdown(f"**{pmf_pdf_label}**")
                    st.latex(result["formula_latex"])
            with fcol2:
                if result.get("formula_cdf_latex"):
                    st.markdown(f"**{t('cdf_prefix', lang)}**")
                    st.latex(result["formula_cdf_latex"])
    elif result.get("formula_latex"):
        st.markdown(f"### {t('formula_header', lang)}")
        st.latex(result["formula_latex"])

    # --- Steps ---
    if result.get("steps"):
        with st.expander(t("steps_title", lang)):
            render_step_cards(result["steps"], final_result=result.get("result") if isinstance(result.get("result"), (int, float)) else None, lang=lang)

    # --- Plot ---
    plot_png_bytes = None
    entry_type = item["entry"]
    if entry_type in ("SLR", "POLY_REG"):
        plot_png_bytes = create_regression_plot(result.get("plot_data"), lang=lang, download_key=f"{item_id}_fit")
        if entry_type == "SLR" and result.get("plot_data"):
            create_residuals_plot(result["plot_data"].get("y_hat"), result["plot_data"].get("residuals"),
                                   lang=lang, download_key=f"{item_id}_resid")
        elif entry_type == "POLY_REG":
            create_residuals_plot(result.get("fitted_values"), result.get("residuals"),
                                   lang=lang, download_key=f"{item_id}_resid")
    elif entry_type == "MULTI_REG":
        create_fitted_vs_actual_plot(result.get("fitted_values"), result.get("actual_values"),
                                      lang=lang, download_key=f"{item_id}_fitted")
        create_residuals_plot(result.get("fitted_values"), result.get("residuals"),
                               lang=lang, download_key=f"{item_id}_resid")
    elif result.get("plot_data"):
        if "hypotheses" in result or "statistic" in result:
            plot_png_bytes = create_hypothesis_test_plot(result["plot_data"], lang=lang, download_key=f"{item_id}_plot")
        else:
            plot_png_bytes = create_distribution_plot(result["plot_data"], lang=lang, download_key=f"{item_id}_plot")

    # --- Descriptive statistics: transposed summary table + real charts ---
    if result.get("table"):
        st.markdown(f"### {t('stats_summary_table_title', lang)}")
        rows = result["table"]
        has_midpoint = "midpoint" in rows[0]
        col_labels = [r.get("class_label", r.get("value")) for r in rows]

        def _col(key):
            return [r[key] for r in rows]

        ni, fi, Fi, fmi, Fmi = _col("frequency"), _col("relative_frequency"), _col("cumulative_rel_freq"), \
            _col("mass_frequency"), _col("cumulative_mass_frequency")

        x_label = "Cᵢ" if has_midpoint else "Xᵢ"
        col_names = [str(i) for i in range(1, len(col_labels) + 1)] + [t("total_col_label", lang)]

        data_dict = {x_label: [str(v) for v in col_labels] + ["—"]}
        if has_midpoint:
            data_dict["Cᵢ (midpoint)"] = [f"{v:.4f}" for v in _col("midpoint")] + ["—"]
        data_dict["nᵢ"] = [f"{v:.4f}" for v in ni] + [f"{sum(ni):.4f}"]
        data_dict["fᵢ"] = [f"{v:.4f}" for v in fi] + [f"{sum(fi):.4f}"]
        data_dict["Fᵢ"] = [f"{v:.4f}" for v in Fi] + [f"{Fi[-1]:.4f}"]
        data_dict["fmᵢ"] = [f"{v:.4f}" for v in fmi] + [f"{sum(fmi):.4f}"]
        data_dict["Fmᵢ"] = [f"{v:.4f}" for v in Fmi] + [f"{Fmi[-1]:.4f}"]

        summary_df = pd.DataFrame(data_dict, index=col_names).T
        st.dataframe(summary_df, width="stretch")
        download_df_button(summary_df.reset_index(), key=f"csv_stats_table_{item_id}", lang=lang,
                            filename=f"{item_id}_summary_table.csv")

    if result.get("lorenz_curve"):
        create_lorenz_chart(result["lorenz_curve"], result.get("gini_index"), lang=lang, download_key=f"{item_id}_lorenz")
    if result.get("boxplot_data"):
        create_boxplot_chart(result["boxplot_data"], lang=lang, download_key=f"{item_id}_box")
    if result.get("scatter_data"):
        create_scatter_chart(result["scatter_data"], result.get("correlation"), lang=lang, download_key=f"{item_id}_scatter")

    # --- Any other tabular / structured content (tables, coefficients, matrices, etc.) ---
    known_keys = {"steps", "result", "plot_data", "properties", "formula_latex", "formula_cdf_latex", "hypotheses",
                  "assumptions", "statistic", "critical_value", "p_value", "decision", "conclusion", "error", "message",
                  "table", "lorenz_curve", "boxplot_data", "scatter_data"}
    extra_keys = [k for k in result.keys() if k not in known_keys]
    if extra_keys:
        with st.expander(t("additional_details_title", lang)):
            for k in extra_keys:
                v = result[k]
                st.markdown(f"**{k.replace('_', ' ').title()}**")
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    extra_df = pd.DataFrame(v)
                    st.dataframe(extra_df, width="stretch")
                    download_df_button(extra_df, key=f"csv_extra_{item_id}_{k}", lang=lang,
                                        filename=f"{item_id}_{k}.csv")
                elif isinstance(v, dict):
                    _render_dict_readable(v, key_prefix=k, lang=lang)
                elif isinstance(v, (pd.DataFrame,)):
                    st.dataframe(v, width="stretch")
                    download_df_button(v, key=f"csv_extra_{item_id}_{k}", lang=lang,
                                        filename=f"{item_id}_{k}.csv")
                else:
                    st.write(v)

    csv_bytes = None
    if result.get("steps"):
        csv_bytes = "\n".join(str(s) for s in result["steps"]).encode("utf-8")
    if csv_bytes:
        st.download_button(t("download_steps", lang), csv_bytes, file_name=f"{item_id}_steps.txt", key=f"txt_steps_{item_id}")

    # --- Full PDF report ---
    try:
        with st.spinner(t("generating_report", lang)):
            pdf_bytes = build_pdf_report(
                result, item, lang=lang,
                settings_used=settings_used,
                input_tables=input_tables,
                plot_png=plot_png_bytes,
            )
        st.download_button(t("download_report_pdf", lang), pdf_bytes, file_name=f"{item_id}_report.pdf",
                            mime="application/pdf", key=f"pdf_report_{item_id}")
    except Exception:
        pass
