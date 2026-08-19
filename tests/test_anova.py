"""
Known-answer tests for statistical_tests/anova/*.py, verified independently against
scipy.stats (one-way ANOVA, Bartlett, Levene) and hand-computed sums of
squares for the two-way, no-replication case.
"""
import numpy as np
import pytest
from scipy import stats as sst

from statistical_tests.anova.anova_one_way import run_anova_one_way
from statistical_tests.anova.anova_two_way_no_replication import run_anova_two_way_no_replication
from statistical_tests.anova.bartlett_test import run_bartlett_test
from statistical_tests.anova.levene_test import run_levene_test
from statistical_tests.anova.brown_forsythe_test import run_brown_forsythe_test
from statistical_tests.anova.cochran_c_test import run_cochran_c_test


def test_anova_one_way_matches_scipy_f_oneway():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_anova_one_way(groups, alpha=0.05)
    f_ref, p_ref = sst.f_oneway(*groups)
    assert r["statistic"] == pytest.approx(f_ref, rel=1e-6)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-4)


def test_anova_one_way_identical_groups_gives_f_zero():
    groups = [[5, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    r = run_anova_one_way(groups, alpha=0.05)
    assert r["statistic"] == pytest.approx(0.0, abs=1e-6)


def test_anova_one_way_eta_squared_between_0_and_1():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_anova_one_way(groups, alpha=0.05)
    assert 0.0 <= r["eta_squared"] <= 1.0


def test_anova_one_way_tukey_runs_when_significant():
    # well-separated groups -> ANOVA should reject, triggering Tukey HSD
    groups = [[1, 2, 1, 2], [20, 21, 19, 22], [40, 41, 39, 42]]
    r = run_anova_one_way(groups, alpha=0.05)
    assert r["decision"] == "reject"
    assert r.get("tukey_hsd") is not None


def test_anova_two_way_no_replication_sums_of_squares():
    # hand-verified SS decomposition (SST = SSA + SSB + SSE) for this matrix
    mat = np.array([[10, 12, 9], [15, 17, 11], [11, 10, 10]], dtype=float)
    r = run_anova_two_way_no_replication(mat, row_labels=["A1", "A2", "A3"], col_labels=["B1", "B2", "B3"])
    table = {row["Source"]: row for row in r["anova_table"]}
    grand_mean = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    ssa = mat.shape[1] * np.sum((row_means - grand_mean) ** 2)
    ssb = mat.shape[0] * np.sum((col_means - grand_mean) ** 2)
    sst_total = np.sum((mat - grand_mean) ** 2)
    sse = sst_total - ssa - ssb
    assert table["Factor A (Rows)"]["SS"] == pytest.approx(ssa, rel=1e-6)
    assert table["Factor B (Columns)"]["SS"] == pytest.approx(ssb, rel=1e-6)
    assert table["Error (Residual)"]["SS"] == pytest.approx(sse, rel=1e-6)
    assert table["Total"]["SS"] == pytest.approx(sst_total, rel=1e-6)


def test_bartlett_matches_scipy():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_bartlett_test(groups, alpha=0.05)
    # NOTE: scipy 1.17.1's bartlett() has an internal bug where it crashes
    # on integer-dtype input (tries to write NaN into an int array). Our
    # production code never hits this because parse_numeric_input() always
    # returns float64 arrays before scipy ever sees the data - but the
    # reference call here must do the same cast, or it hits the scipy bug
    # directly on plain Python int lists.
    groups_float = [[float(x) for x in g] for g in groups]
    stat_ref, p_ref = sst.bartlett(*groups_float)
    assert r["statistic"] == pytest.approx(stat_ref, rel=1e-6)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-4)


def test_levene_matches_scipy_median_center():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_levene_test(groups, center="median", alpha=0.05)
    stat_ref, p_ref = sst.levene(*groups, center="median")
    assert r["statistic"] == pytest.approx(stat_ref, rel=1e-6)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-4)


def test_levene_matches_scipy_mean_center():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_levene_test(groups, center="mean", alpha=0.05)
    stat_ref, p_ref = sst.levene(*groups, center="mean")
    assert r["statistic"] == pytest.approx(stat_ref, rel=1e-6)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-4)


def test_brown_forsythe_matches_scipy_median_center():
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 9]]
    r = run_brown_forsythe_test(groups, alpha=0.05)
    stat_ref, p_ref = sst.levene(*groups, center="median")
    assert r["statistic"] == pytest.approx(stat_ref, rel=1e-6)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-4)


def test_brown_forsythe_matches_levene_median_center():
    # Brown-Forsythe is exactly Levene's test centered on the median.
    groups = [[10, 12, 9, 15], [22, 25, 19, 30], [5, 6, 4, 8]]
    r_bf = run_brown_forsythe_test(groups, alpha=0.05)
    r_lev = run_levene_test(groups, center="median", alpha=0.05)
    assert r_bf["statistic"] == pytest.approx(r_lev["statistic"], rel=1e-9)
    assert r_bf["p_value"] == pytest.approx(r_lev["p_value"], rel=1e-9)


def test_cochran_c_statistic_is_max_variance_over_sum():
    groups = [[1, 2, 3, 4], [5, 6, 7, 20], [2, 4, 6, 9]]
    r = run_cochran_c_test(groups, alpha=0.05)
    variances = [np.var(g, ddof=1) for g in groups]
    expected_stat = max(variances) / sum(variances)
    assert r["statistic"] == pytest.approx(expected_stat, rel=1e-9)
    assert r["sample_stats"]["max_variance_group"] == 2  # 1-indexed, group B has the biggest spread


def test_cochran_c_two_groups_matches_two_sided_f_test():
    # With k=2 groups, Cochran's C is algebraically equivalent to a two-sided
    # F-test for equality of variances (alpha split across k=2 tails).
    g1 = [10, 12, 9, 15, 11, 13, 8, 14, 10, 12]
    g2 = [5, 25, 2, 30, 1, 28, 4, 22, 6, 27]
    r = run_cochran_c_test([g1, g2], alpha=0.05)
    var1, var2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    f_stat = max(var1, var2) / min(var1, var2)
    f_crit = sst.f.ppf(1 - 0.025, 9, 9)
    assert r["critical_value"] == pytest.approx(f_crit / (1 + f_crit), rel=1e-9)
    assert r["decision"] == ("reject" if f_stat > f_crit else "fail")


def test_cochran_c_rejects_unequal_group_sizes():
    with pytest.raises(ValueError):
        run_cochran_c_test([[1, 2, 3], [1, 2, 3, 4]], alpha=0.05)


def test_cochran_c_equal_variances_gives_low_statistic_and_fails_to_reject():
    groups = [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [0, 1, 2, 3, 4]]
    r = run_cochran_c_test(groups, alpha=0.05)
    assert r["decision"] == "fail"
    assert r["p_value"] > 0.05
