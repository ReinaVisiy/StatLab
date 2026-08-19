"""Parameter widgets, significance/tail controls, and the Level 3
data-entry page: dispatches on each registry item's entry pattern to
render the right inputs and build the kwargs for its backend function."""
import inspect
import importlib

import numpy as np
import pandas as pd
import streamlit as st

from core.helpers import safe_compute, expand_frequency_data
from core.registry import SUITES, get_item
from core.param_solver import (
    solve_for_parameter, is_solvable_param,
    SOLVABLE_QUERY_TYPES_DISCRETE, SOLVABLE_QUERY_TYPES_CONTINUOUS,
)
from i18n.translations import t
from core.ui._shared import _nav, _lang, _item_name, _item_desc, _state_key
from core.ui.tables import _numeric_table, _col_to_array

def _param_input(item_id, spec):
    key = _state_key(item_id, f"param_{spec['name']}")
    label = spec["label"]
    default = spec.get("default", 0.0)
    if spec["type"] == "vec":
        val = st.text_input(label, value=str(st.session_state.get(key, default)), key=key)
        return [float(x) for x in val.replace(",", " ").split()]
    if spec["type"] in ("posint", "int"):
        return st.number_input(label, value=int(st.session_state.get(key, default)), step=1, key=key)
    if spec["type"] == "prob":
        return st.slider(label, 0.0, 1.0, float(st.session_state.get(key, default)), key=key)
    if spec["type"] == "pos":
        return st.number_input(label, value=float(st.session_state.get(key, default)), min_value=0.0001, key=key)
    return st.number_input(label, value=float(st.session_state.get(key, default)), key=key)

def _alpha_tail_inputs(item_id, tails=True, lang="en"):
    key_a = _state_key(item_id, "alpha")
    alpha = st.select_slider(t("significance_level", lang), options=[0.01, 0.05, 0.10],
                              value=st.session_state.get(key_a, 0.05), key=key_a)
    alternative = "two-sided"
    if tails:
        key_t = _state_key(item_id, "tail")
        tail_options = [t("two_tailed", lang), t("left_tailed", lang), t("right_tailed", lang)]
        tail_label = st.radio(t("tail_type", lang), tail_options, key=key_t, horizontal=True)
        alternative = {tail_options[0]: "two-sided", tail_options[1]: "less", tail_options[2]: "greater"}[tail_label]
    return alpha, alternative


def _resolve_func(module_path, func_name):
    mod = importlib.import_module(module_path)
    return getattr(mod, func_name)

def render_detail(suite_key, item_id):
    lang = _lang()
    item = get_item(suite_key, item_id)
    suite = SUITES[suite_key]

    if st.button("← " + (suite["title_en"] if lang == "en" else suite["title_fr"])):
        _nav("suite", suite=suite_key)

    st.markdown(f"## {_item_name(item, lang)}")

    with st.expander(t("what_is_this_test", lang)):
        st.write(_item_desc(item, lang))
        st.caption(t("theory_note_caption", lang))

    st.markdown(f"### {t('data_input_section', lang)}")

    entry = item["entry"]
    call_kwargs = {}
    error = None

    try:
        if entry == "DISTRIBUTION":
            solvable_params = [spec for spec in item["params_spec"] if is_solvable_param(spec)]
            is_discrete_law = "P(X=k)" in item["query_types"]
            solve_query_types = SOLVABLE_QUERY_TYPES_DISCRETE if is_discrete_law else SOLVABLE_QUERY_TYPES_CONTINUOUS

            solve_mode = False
            if solvable_params:
                solve_mode = st.checkbox(t("solve_for_param_toggle", lang), key=_state_key(item_id, "solve_mode"))

            if solve_mode:
                solve_for = st.selectbox(
                    t("solve_for_param_label", lang),
                    [s["name"] for s in solvable_params],
                    format_func=lambda n: next(s["label"] for s in solvable_params if s["name"] == n),
                    key=_state_key(item_id, "solve_for"),
                )
                solve_spec = next(s for s in solvable_params if s["name"] == solve_for)
                other_specs = [s for s in item["params_spec"] if s["name"] != solve_for]
                other_params = {}
                cols2 = st.columns(2) if other_specs else [st]
                for i, spec in enumerate(other_specs):
                    with (cols2[i % 2] if other_specs else st):
                        other_params[spec["name"]] = _param_input(item_id, spec)
                sqt = st.selectbox(t("solve_query_type_label", lang), solve_query_types, key=_state_key(item_id, "solve_qt"))
                x_step = 1.0 if is_discrete_law else 0.01
                x_val = st.number_input(t("solve_known_x_label", lang), value=1.0, step=x_step, key=_state_key(item_id, "solve_x"))
                target_p = st.slider(t("solve_target_p_label", lang), 0.0, 1.0, 0.5, key=_state_key(item_id, "solve_p"))
                call_kwargs = dict(mode="solve_param", base_params=other_params, solve_for=solve_for,
                                    param_spec=solve_spec, query_type=sqt, x_val=x_val, target_p=target_p)
            else:
                params = {}
                cols = st.columns(2) if item["params_spec"] else [st]
                for i, spec in enumerate(item["params_spec"]):
                    with (cols[i % 2] if item["params_spec"] else st):
                        params[spec["name"]] = _param_input(item_id, spec)
                qt_key = _state_key(item_id, "query_type")
                query_type = st.selectbox(t("query_type_label", lang), item["query_types"], key=qt_key)
                k = a = b = None
                if query_type in ("P(X=k)", "P(X<=k)", "P(X<k)", "P(X>k)", "P(X>=k)"):
                    k = st.number_input(t("k_label", lang), value=1.0, key=_state_key(item_id, "k"))
                elif query_type in ("P(X<=a)", "P(X<a)", "P(X>a)", "P(X>=a)"):
                    k = st.number_input(t("a_lower_label", lang), value=0.0, key=_state_key(item_id, "k_as_a"))
                elif query_type == "f(x)":
                    k = st.number_input(t("x_label", lang), value=0.0, key=_state_key(item_id, "x"))
                elif query_type == "P(a<=X<=b)":
                    a = st.number_input(t("a_lower_label", lang), value=0.0, key=_state_key(item_id, "a"))
                    b = st.number_input(t("b_upper_label", lang), value=1.0, key=_state_key(item_id, "b"))
                elif query_type == "inverse":
                    k = st.slider(t("target_cum_prob", lang), 0.0, 1.0, 0.5, key=_state_key(item_id, "inv_p"))
                call_kwargs = dict(params=params, query_type=query_type, k=k, a=a, b=b)

        elif entry in ("DESC_DISCRETE",):
            freq_mode = st.radio(t("freq_input_type_label", lang),
                                 [t("freq_input_effective", lang), t("freq_input_relative", lang)],
                                 key=_state_key(item_id, "freqmode"))
            is_relative = freq_mode == t("freq_input_relative", lang)
            st.caption(t("freq_col_relative_caption", lang) if is_relative else t("freq_col_effective_caption", lang))
            df = _numeric_table(item_id, "data", ["value", "frequency"], lang=lang)
            values = _col_to_array(df["value"])
            freqs = _col_to_array(df["frequency"]) if "frequency" in df else None
            if is_relative and freqs is not None and len(freqs) > 0:
                total_n = st.number_input(t("total_n_optional_label", lang), value=0, min_value=0, step=1,
                                           key=_state_key(item_id, "totaln"))
                freq_sum = float(np.sum(freqs))
                if freq_sum > 0 and abs(freq_sum - 1.0) > 0.02:
                    st.warning(t("freq_relative_sum_warning", lang).format(total=freq_sum))
                if total_n > 0:
                    freqs = freqs * total_n
            call_kwargs = dict(values=values, frequencies=freqs)

        elif entry == "DESC_CONTINUOUS":
            freq_mode = st.radio(t("freq_input_type_label", lang),
                                 [t("freq_input_effective", lang), t("freq_input_relative", lang)],
                                 key=_state_key(item_id, "freqmode"))
            is_relative = freq_mode == t("freq_input_relative", lang)
            st.caption(t("enter_class_bounds_caption", lang))
            st.caption(t("freq_col_relative_caption", lang) if is_relative else t("freq_col_effective_caption", lang))
            df = _numeric_table(item_id, "data", ["lower", "upper", "frequency"], lang=lang)
            df_num = df.dropna().copy()
            df_num["lower"] = pd.to_numeric(df_num["lower"], errors="coerce")
            df_num["upper"] = pd.to_numeric(df_num["upper"], errors="coerce")
            df_num["frequency"] = pd.to_numeric(df_num["frequency"], errors="coerce")
            df_num = df_num.dropna()
            classes = [(lo, up) for lo, up in zip(df_num["lower"], df_num["upper"])]
            freqs = np.array(df_num["frequency"], dtype=float)
            if is_relative and len(freqs) > 0:
                total_n = st.number_input(t("total_n_optional_label", lang), value=0, min_value=0, step=1,
                                           key=_state_key(item_id, "totaln"))
                freq_sum = float(np.sum(freqs))
                if freq_sum > 0 and abs(freq_sum - 1.0) > 0.02:
                    st.warning(t("freq_relative_sum_warning", lang).format(total=freq_sum))
                if total_n > 0:
                    freqs = freqs * total_n
            call_kwargs = dict(classes=classes, frequencies=list(freqs))

        elif entry in ("BIVARIATE_TEST", "BIVARIATE_DESC", "SLR", "POLY_REG"):
            df = _numeric_table(item_id, "data", ["X", "Y"], lang=lang)
            x = _col_to_array(df["X"]); y = _col_to_array(df["Y"])
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]
            if entry == "BIVARIATE_DESC":
                call_kwargs = dict(x=x, y=y)
            elif entry == "SLR":
                alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
                x_predict = st.number_input(t("predict_y_at_x_label", lang), value=float(np.mean(x)) if n else 0.0, key=_state_key(item_id, "xpred"))
                call_kwargs = dict(x_data=x, y_data=y, x_predict=x_predict, alpha=alpha)
            elif entry == "POLY_REG":
                alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
                degree = st.slider(t("polynomial_degree_label", lang), 1, 5, 2, key=_state_key(item_id, "degree"))
                call_kwargs = dict(x_data=x, y_data=y, degree=degree, alpha=alpha)
            else:
                alpha, alternative = _alpha_tail_inputs(item_id, lang=lang)
                extra = {}
                if item_id == "pearson_correlation":
                    extra["confidence_level"] = 1 - alpha
                call_kwargs = dict(data1=x, data2=y, alternative=alternative, alpha=alpha, **extra)

        elif entry == "ONE_SAMPLE":
            mode = st.radio(f"{t('summary_stats_toggle', lang)} / {t('raw_data_toggle', lang)}",
                             [t("raw_data_toggle", lang), t("summary_stats_toggle", lang)], key=_state_key(item_id, "mode"))
            mu0 = st.number_input(t("hypothesized_mean_label", lang), value=0.0, key=_state_key(item_id, "mu0"))
            if item_id == "z_test_one_sample":
                pop_std = st.number_input(t("population_sigma_known_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "popstd"))
            alpha, alternative = _alpha_tail_inputs(item_id, lang=lang)
            if mode == t("raw_data_toggle", lang):
                df = _numeric_table(item_id, "data", ["value"], lang=lang)
                data_arr = _col_to_array(df["value"])
                call_kwargs = dict(data_input=data_arr, mu0=mu0, alternative=alternative, alpha=alpha)
            else:
                sample_mean = st.number_input(t("sample_mean_label", lang), value=0.0, key=_state_key(item_id, "sm"))
                sample_size = st.number_input(t("sample_size_n", lang), value=30, min_value=2, step=1, key=_state_key(item_id, "sn"))
                call_kwargs = dict(sample_mean=sample_mean, sample_size=sample_size, mu0=mu0, alternative=alternative, alpha=alpha)
                if item_id == "t_test_one_sample":
                    call_kwargs["sample_std"] = st.number_input(t("sample_std_dev_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "ss"))
            if item_id == "z_test_one_sample":
                call_kwargs["pop_std"] = pop_std

        elif entry == "TWO_SAMPLE":
            supports_summary = item_id in ("t_test_two_sample", "t_test_paired", "f_test_variance")
            mode = "raw"
            if supports_summary:
                mode_label = st.radio(t("input_mode_label", lang), [t("raw_data_toggle", lang), t("summary_stats_toggle", lang)], key=_state_key(item_id, "mode"))
                mode = "raw" if mode_label == t("raw_data_toggle", lang) else "summary"
            alpha, alternative = _alpha_tail_inputs(item_id, lang=lang)
            if mode == "raw":
                df = _numeric_table(item_id, "data", ["Group 1", "Group 2"], lang=lang)
                g1 = _col_to_array(df["Group 1"]); g2 = _col_to_array(df["Group 2"])
                if item_id == "t_test_two_sample":
                    call_kwargs = dict(data1=g1, data2=g2, alternative=alternative, alpha=alpha)
                elif item_id == "t_test_paired":
                    call_kwargs = dict(data1=g1, data2=g2, alternative=alternative, alpha=alpha)
                elif item_id == "f_test_variance":
                    call_kwargs = dict(data1=g1, data2=g2, alternative=alternative, alpha=alpha)
                elif item_id == "mann_whitney":
                    call_kwargs = dict(data1=g1, data2=g2, alternative=alternative, alpha=alpha)
                elif item_id in ("wilcoxon_signed_rank", "sign_test"):
                    mu0 = st.number_input(t("mu0_single_or_ignored_label", lang), value=0.0, key=_state_key(item_id, "mu0"))
                    call_kwargs = dict(data1=g1, data2=g2 if len(g2) else None, mu0=mu0, alternative=alternative, alpha=alpha)
            else:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**{t('group_label', lang)} 1**")
                    if item_id == "t_test_two_sample":
                        mean1 = st.number_input(t("mean_1_label", lang), value=0.0, key=_state_key(item_id, "m1"))
                        std1 = st.number_input(t("std_1_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "s1"))
                        n1 = st.number_input(t("n_1_label", lang), value=30, min_value=2, step=1, key=_state_key(item_id, "n1"))
                    elif item_id == "f_test_variance":
                        var1 = st.number_input(t("variance_1_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "v1"))
                        n1 = st.number_input(t("n_1_label", lang), value=30, min_value=2, step=1, key=_state_key(item_id, "n1"))
                    elif item_id == "t_test_paired":
                        mean_diff = st.number_input(t("mean_of_differences_label", lang), value=0.0, key=_state_key(item_id, "md"))
                        std_diff = st.number_input(t("std_dev_of_differences_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "sd"))
                        n_pairs = st.number_input(t("number_of_pairs_label", lang), value=10, min_value=2, step=1, key=_state_key(item_id, "np"))
                        mu0 = st.number_input(t("mu0_hyp_diff_label", lang), value=0.0, key=_state_key(item_id, "mu0p"))
                if item_id in ("t_test_two_sample", "f_test_variance"):
                    with c2:
                        st.markdown(f"**{t('group_label', lang)} 2**")
                        if item_id == "t_test_two_sample":
                            mean2 = st.number_input(t("mean_2_label", lang), value=0.0, key=_state_key(item_id, "m2"))
                            std2 = st.number_input(t("std_2_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "s2"))
                            n2 = st.number_input(t("n_2_label", lang), value=30, min_value=2, step=1, key=_state_key(item_id, "n2"))
                            call_kwargs = dict(mean1=mean1, std1=std1, n1=n1, mean2=mean2, std2=std2, n2=n2, alternative=alternative, alpha=alpha)
                        elif item_id == "f_test_variance":
                            var2 = st.number_input(t("variance_2_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "v2"))
                            n2 = st.number_input(t("n_2_label", lang), value=30, min_value=2, step=1, key=_state_key(item_id, "n2"))
                            call_kwargs = dict(var1=var1, n1=n1, var2=var2, n2=n2, alternative=alternative, alpha=alpha)
                elif item_id == "t_test_paired":
                    call_kwargs = dict(mean_diff=mean_diff, std_diff=std_diff, n_pairs=n_pairs, mu0=mu0, alternative=alternative, alpha=alpha)

        elif entry == "MULTI_GROUP":
            n_groups = st.number_input(t("number_of_groups_label", lang), min_value=2, max_value=10, value=3, step=1, key=_state_key(item_id, "ngroups"))
            cols = [f"Group {chr(65+i)}" for i in range(int(n_groups))]
            df = _numeric_table(item_id, "data", cols, lang=lang)
            groups = [_col_to_array(df[c]).tolist() for c in cols]
            if item_id == "levene_test":
                center = st.selectbox(t("centering_label", lang), ["median", "mean"],
                                       format_func=lambda v: t("center_median_label", lang) if v == "median" else t("center_mean_label", lang),
                                       key=_state_key(item_id, "center"))
                alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
                call_kwargs = dict(groups=groups, center=center, alpha=alpha)
            elif item_id == "anova_one_way":
                alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
                call_kwargs = dict(groups=groups, group_labels=cols, alpha=alpha)
            else:
                alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
                call_kwargs = dict(groups=groups, alpha=alpha)

        elif entry == "ONE_PROPORTION":
            x_successes = st.number_input(t("number_of_successes_label", lang), min_value=0, value=20, step=1, key=_state_key(item_id, "x"))
            n_trials = st.number_input(t("number_of_trials_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n"))
            p0 = st.slider(t("hypothesized_proportion_label", lang), 0.0, 1.0, 0.5, key=_state_key(item_id, "p0"))
            alpha, alternative = _alpha_tail_inputs(item_id, lang=lang)
            call_kwargs = dict(x_successes=x_successes, n_trials=n_trials, p0=p0, alternative=alternative, alpha=alpha)

        elif entry == "TWO_PROPORTION":
            c1, c2 = st.columns(2)
            with c1:
                x1 = st.number_input(t("successes_group1_label", lang), min_value=0, value=20, step=1, key=_state_key(item_id, "x1"))
                n1 = st.number_input(t("trials_group1_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n1"))
            with c2:
                x2 = st.number_input(t("successes_group2_label", lang), min_value=0, value=25, step=1, key=_state_key(item_id, "x2"))
                n2 = st.number_input(t("trials_group2_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n2"))
            alpha, alternative = _alpha_tail_inputs(item_id, lang=lang)
            call_kwargs = dict(x1=x1, n1=n1, x2=x2, n2=n2, alternative=alternative, alpha=alpha)

        elif entry == "CI":
            ci_type = st.selectbox(t("ci_estimating_label", lang),
                                    ["mean_t", "mean_z", "proportion", "diff_means", "diff_proportions"],
                                    format_func=lambda v: {
                                        "mean_t": t("ci_mean_t_label", lang),
                                        "mean_z": t("ci_mean_z_label", lang),
                                        "proportion": t("ci_proportion_label", lang),
                                        "diff_means": t("ci_diff_means_label", lang),
                                        "diff_proportions": t("ci_diff_proportions_label", lang),
                                    }[v],
                                    key=_state_key(item_id, "citype"))
            confidence_level = st.select_slider(t("confidence_level_label", lang), options=[0.90, 0.95, 0.99], value=0.95, key=_state_key(item_id, "conf"))
            call_kwargs = dict(ci_type=ci_type, confidence_level=confidence_level)
            if ci_type in ("mean_t", "mean_z"):
                df = _numeric_table(item_id, "data", ["value"], lang=lang)
                data_arr = _col_to_array(df["value"])
                call_kwargs["data_input"] = data_arr if len(data_arr) else None
                if ci_type == "mean_z":
                    call_kwargs["pop_std"] = st.number_input(t("population_sigma_optional_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "popstd"))
            elif ci_type == "proportion":
                call_kwargs["x_successes"] = st.number_input(t("successes_label", lang), min_value=0, value=20, step=1, key=_state_key(item_id, "x"))
                call_kwargs["n_trials"] = st.number_input(t("trials_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n"))
            elif ci_type == "diff_means":
                variance_mode = st.selectbox(
                    t("variance_assumption_label", lang),
                    ["welch", "pooled", "known"],
                    format_func=lambda v: {
                        "welch": t("variance_welch_label", lang),
                        "pooled": t("variance_pooled_label", lang),
                        "known": t("variance_known_label", lang)
                    }[v],
                    key=_state_key(item_id, "varmode"))
                df = _numeric_table(item_id, "data", ["Group 1", "Group 2"], lang=lang)
                call_kwargs["data_input"] = _col_to_array(df["Group 1"])
                call_kwargs["data2_input"] = _col_to_array(df["Group 2"])
                if variance_mode == "pooled":
                    call_kwargs["ci_type"] = "diff_means_pooled"
                elif variance_mode == "known":
                    call_kwargs["ci_type"] = "diff_means_z"
                    c1, c2 = st.columns(2)
                    with c1:
                        call_kwargs["pop_std"] = st.number_input(t("population_sigma1_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "popstd1"))
                    with c2:
                        call_kwargs["pop_std2"] = st.number_input(t("population_sigma2_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "popstd2"))
            elif ci_type == "diff_proportions":
                c1, c2 = st.columns(2)
                with c1:
                    call_kwargs["x_successes"] = st.number_input(t("successes_group1_label", lang), min_value=0, value=20, step=1, key=_state_key(item_id, "x1"))
                    call_kwargs["n_trials"] = st.number_input(t("trials_group1_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n1"))
                with c2:
                    call_kwargs["x_successes2"] = st.number_input(t("successes_group2_label", lang), min_value=0, value=25, step=1, key=_state_key(item_id, "x2"))
                    call_kwargs["n_trials2"] = st.number_input(t("trials_group2_label", lang), min_value=1, value=50, step=1, key=_state_key(item_id, "n2"))

        elif entry == "SAMPLE_SIZE":
            calc_type = st.selectbox(t("calc_sample_size_for_label", lang), ["mean", "proportion"],
                                     format_func=lambda v: t("center_mean_label", lang) if v == "mean" else t("ci_proportion_label", lang),
                                     key=_state_key(item_id, "calctype"))
            confidence_level = st.select_slider(t("confidence_level_label", lang), options=[0.90, 0.95, 0.99], value=0.95, key=_state_key(item_id, "conf"))
            margin_of_error = st.number_input(t("margin_of_error_label", lang), value=0.05, min_value=0.0001, key=_state_key(item_id, "moe"))
            call_kwargs = dict(calc_type=calc_type, margin_of_error=margin_of_error, confidence_level=confidence_level)
            if calc_type == "mean":
                call_kwargs["pop_std"] = st.number_input(t("estimated_pop_sigma_label", lang), value=1.0, min_value=0.0001, key=_state_key(item_id, "popstd"))
            else:
                call_kwargs["estimated_prop"] = st.slider(t("estimated_proportion_phat_label", lang), 0.0, 1.0, 0.5, key=_state_key(item_id, "phat"))

        elif entry == "RUNS":
            df = _numeric_table(item_id, "data", ["value"], lang=lang)
            data_arr = _col_to_array(df["value"])
            cutoff = st.selectbox(t("cutoff_type_label", lang), ["median", "mean", "custom"],
                                    format_func=lambda v: {"median": t("center_median_label", lang), "mean": t("center_mean_label", lang), "custom": t("cutoff_custom_label", lang)}[v],
                                    key=_state_key(item_id, "cutoff"))
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs = dict(data_input=data_arr, cutoff=cutoff, alpha=alpha)
            if cutoff == "custom":
                call_kwargs["custom_cutoff"] = st.number_input(t("custom_cutoff_value_label", lang), value=0.0, key=_state_key(item_id, "cc"))

        elif entry == "FACTOR_GRID":
            n_rows = st.number_input(t("factor_a_levels_rows_label", lang), min_value=2, max_value=10, value=3, step=1, key=_state_key(item_id, "nrows"))
            n_cols = st.number_input(t("factor_b_levels_cols_label", lang), min_value=2, max_value=10, value=3, step=1, key=_state_key(item_id, "ncols"))
            cols = [f"B{i+1}" for i in range(int(n_cols))]
            df = _numeric_table(item_id, "data", cols, min_rows=int(n_rows), lang=lang)
            mat = df.head(int(n_rows))[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs = dict(data_matrix=mat, row_labels=[f"A{i+1}" for i in range(int(n_rows))], col_labels=cols, alpha=alpha)

        elif entry == "TWOWAY_REP":
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            n_rows = st.number_input(t("factor_a_levels_rows_label", lang), min_value=2, max_value=10, value=2, step=1, key=_state_key(item_id, "twrep_nrows"))
            n_cols = st.number_input(t("factor_b_levels_cols_label", lang), min_value=2, max_value=10, value=2, step=1, key=_state_key(item_id, "twrep_ncols"))
            n_rep = st.number_input(t("replicates_per_cell_label", lang), min_value=2, max_value=20, value=2, step=1, key=_state_key(item_id, "twrep_nrep"))
            st.caption(t("grid_comma_caption", lang).format(n=int(n_rep)))
            grid_cols = [f"B{i+1}" for i in range(int(n_cols))]
            grid_df = _numeric_table(item_id, "grid", grid_cols, min_rows=int(n_rows), lang=lang)
            rows_used = grid_df.head(int(n_rows))
            long_rows = []
            for i in range(min(int(n_rows), len(rows_used))):
                row_label = f"A{i+1}"
                for c in grid_cols:
                    cell_val = rows_used.iloc[i][c]
                    if cell_val is None or str(cell_val).strip() == "":
                        continue
                    for piece in str(cell_val).split(","):
                        piece = piece.strip()
                        if piece == "":
                            continue
                        try:
                            v = float(piece)
                        except ValueError:
                            continue
                        long_rows.append({"FactorA": row_label, "FactorB": c, "Response": v})
            clean = pd.DataFrame(long_rows, columns=["FactorA", "FactorB", "Response"])
            call_kwargs = dict(df_data=clean, factor_a_col="FactorA", factor_b_col="FactorB", response_col="Response", alpha=alpha) if not clean.empty else None

        elif entry == "MATRIX_VARS":
            n_vars = st.number_input(t("number_of_variables_label", lang), min_value=2, max_value=8, value=3, step=1, key=_state_key(item_id, "nvars"))
            cols = [f"Var{i+1}" for i in range(int(n_vars))]
            df = _numeric_table(item_id, "data", cols, lang=lang)
            clean = df.apply(pd.to_numeric, errors="coerce").dropna()
            call_kwargs = dict(data_frame=clean, var_cols=cols)

        elif entry == "MULTI_REG":
            n_pred = st.number_input(t("number_of_predictors_label", lang), min_value=1, max_value=8, value=2, step=1, key=_state_key(item_id, "npred"))
            x_cols = [f"X{i+1}" for i in range(int(n_pred))]
            cols = ["Y"] + x_cols
            df = _numeric_table(item_id, "data", cols, lang=lang)
            clean = df.apply(pd.to_numeric, errors="coerce").dropna()
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs = dict(df_data=clean, y_col="Y", x_cols=x_cols, alpha=alpha)

        elif entry in ("GOF_DISCRETE", "GOF_CONTINUOUS"):
            st.caption(t("freq_col_effective_caption", lang))
            df = _numeric_table(item_id, "data", ["value", "frequency"], lang=lang)
            values = _col_to_array(df["value"])
            freqs = _col_to_array(df["frequency"]) if "frequency" in df else None
            data_arr = expand_frequency_data(values, freqs if freqs is not None and len(freqs) == len(values) else None)
            extra = {}
            for spec in item.get("law_params", []):
                extra[spec["name"]] = _param_input(item_id, spec)

            estimable = item.get("estimable_params", [])
            if estimable:
                mode = st.radio(t("gof_param_mode_label", lang),
                                 [t("gof_param_mode_estimate", lang), t("gof_param_mode_given", lang)],
                                 key=_state_key(item_id, "parammode"))
                if mode == t("gof_param_mode_given", lang):
                    cols = st.columns(len(estimable))
                    for c, spec in zip(cols, estimable):
                        with c:
                            extra[f"{spec['name']}_given"] = _param_input(item_id, spec)

            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs = dict(data_input=data_arr, alpha=alpha, **extra)
            if entry == "GOF_CONTINUOUS":
                st.caption(t("enter_class_edges_caption", lang))
                edges_df = _numeric_table(item_id, "edges", ["edge"], lang=lang)
                edges = sorted(_col_to_array(edges_df["edge"]).tolist())
                call_kwargs["class_edges"] = edges

        elif entry == "GOF_MULTINOMIAL":
            df = _numeric_table(item_id, "data", ["category", "observed_count", "hypothesized_prob"], lang=lang)
            clean = df.dropna()
            call_kwargs = dict(
                observed_counts=pd.to_numeric(clean["observed_count"], errors="coerce").tolist(),
                hypothesized_probs=pd.to_numeric(clean["hypothesized_prob"], errors="coerce").tolist(),
                category_labels=clean["category"].astype(str).tolist(),
            )
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs["alpha"] = alpha

        elif entry == "CONTINGENCY":
            n_rows = st.number_input(t("number_of_rows_label", lang), min_value=2, max_value=10, value=2, step=1, key=_state_key(item_id, "nrows"))
            n_cols = st.number_input(t("number_of_columns_label", lang), min_value=2, max_value=10, value=2, step=1, key=_state_key(item_id, "ncols"))
            cols = [f"Col{i+1}" for i in range(int(n_cols))]
            df = _numeric_table(item_id, "data", cols, min_rows=int(n_rows), lang=lang)
            mat = df.head(int(n_rows))[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            alpha, _ = _alpha_tail_inputs(item_id, tails=False, lang=lang)
            call_kwargs = dict(contingency_matrix=mat, row_labels=[f"Row{i+1}" for i in range(int(n_rows))], col_labels=cols, alpha=alpha)

        else:
            st.warning(f"No data-entry pattern implemented yet for entry type '{entry}'.")
            call_kwargs = None

    except Exception as e:
        error = str(e)

    st.divider()
    if error:
        st.error(f"Input error: {error}")

    if call_kwargs is not None and st.button(f"✅ {t('calculate_button', lang)}", type="primary", width="stretch"):
        func = _resolve_func(item["module"], item["func"])
        if call_kwargs.get("mode") == "solve_param":
            solve_kwargs = {k: v for k, v in call_kwargs.items() if k != "mode"}
            with st.spinner(t("computing_spinner", lang)):
                result = safe_compute(solve_for_parameter, func, lang=lang, **solve_kwargs)
            st.session_state[f"result__{item_id}"] = result
            law_params = dict(solve_kwargs["base_params"])
            if not result.get("error"):
                law_params[solve_kwargs["solve_for"]] = result["solved_parameter"]["value_str"]
            st.session_state[f"lawparams__{item_id}"] = law_params
        else:
            if "lang" in inspect.signature(func).parameters:
                call_kwargs["lang"] = lang
            with st.spinner(t("computing_spinner", lang)):
                result = safe_compute(func, **call_kwargs)
            st.session_state[f"result__{item_id}"] = result
            if entry == "DISTRIBUTION":
                st.session_state[f"lawparams__{item_id}"] = call_kwargs.get("params", {})
        _nav("results", suite=suite_key, item=item_id)
