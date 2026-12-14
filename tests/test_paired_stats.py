"""Tests for src/suplat/eval/paired_stats.py: the Nadeau & Bengio (2003)
corrected resampled t-test (`corrected_resampled_ttest`/`paired_comparison`)
and the new Holm (1979) step-down correction (`holm_correction`).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as _t_dist
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.eval.paired_stats import corrected_resampled_ttest, holm_correction, paired_comparison


# ── corrected_resampled_ttest ───────────────────────────────────────────────

def test_correction_term_equals_one_over_k_plus_n_test_over_n_train():
    """The Nadeau-Bengio correction term is 1/K + n_test/n_train, applied
    as se = sqrt(correction * var_d). Recover the correction term from the
    function's own outputs (se**2 / var_d) and check it against the
    formula directly, for an n_train/n_test pair that isn't 1:1 so the two
    terms can't accidentally cancel into something else."""
    diffs = np.array([0.1, -0.2, 0.3, -0.1, 0.05])
    n_train, n_test = 100.0, 25.0
    k = len(diffs)
    _, var_d, se, _, _, _ = corrected_resampled_ttest(diffs, n_train, n_test)
    recovered_correction = (se ** 2) / var_d
    assert recovered_correction == pytest.approx(1.0 / k + n_test / n_train)


def test_hand_worked_example_returns_expected_t_and_p():
    """diffs = [1, 2, 3, 4, 5], n_train=10, n_test=5 (K=5):
      mean(d) = 3, var(d, ddof=1) = 2.5
      correction = 1/5 + 5/10 = 0.7
      se = sqrt(0.7 * 2.5) = sqrt(1.75)
      t = 3 / sqrt(1.75), df = 4
    Checked against that closed-form arithmetic (not a second call to the
    function under test), plus the two-sided p-value via an independent
    scipy.stats.t call -- there's no simpler closed form for a Student-t
    tail probability, so scipy's own CDF is the appropriate ground truth
    there, exactly as instructed for the n_test/n_train=0 check below.
    """
    diffs = [1, 2, 3, 4, 5]
    mean_d, var_d, se, t_stat, p_val, df = corrected_resampled_ttest(diffs, n_train=10.0, n_test=5.0)

    expected_mean = 3.0
    expected_var = 2.5
    expected_se = np.sqrt(0.7 * 2.5)
    expected_t = expected_mean / expected_se
    expected_p = 2.0 * _t_dist.sf(abs(expected_t), 4)

    assert mean_d == pytest.approx(expected_mean)
    assert var_d == pytest.approx(expected_var)
    assert se == pytest.approx(expected_se)
    assert t_stat == pytest.approx(expected_t)
    assert df == 4
    assert p_val == pytest.approx(expected_p)


def test_zero_n_test_over_n_train_reduces_to_ordinary_paired_ttest():
    """With n_test/n_train = 0, the correction term collapses to 1/K --
    the ordinary (uncorrected) paired-t standard error -- so the corrected
    test must exactly reproduce scipy.stats.ttest_rel(diffs, 0) (a paired
    t-test of `diffs` against an all-zero comparator, i.e. a one-sample
    t-test of the differences against zero, which is what a paired t-test
    of two samples whose difference is `diffs` reduces to)."""
    diffs = np.array([1.5, -0.5, 2.0, 0.0, 1.0])

    mean_d, var_d, se, t_stat, p_val, df = corrected_resampled_ttest(diffs, n_train=1000.0, n_test=0.0)
    ref = ttest_rel(diffs, np.zeros_like(diffs))

    assert t_stat == pytest.approx(ref.statistic)
    assert p_val == pytest.approx(ref.pvalue)
    assert df == ref.df

def test_corrected_ttest_matches_hand_computation():
    diffs = np.array([0.01, 0.02, -0.01, 0.03, 0.02])
    n_train, n_test = 100.0, 20.0
    mean_d, var_d, se, t_stat, p_val, df = corrected_resampled_ttest(diffs, n_train, n_test)

    k = len(diffs)
    expected_mean = diffs.mean()
    expected_var = diffs.var(ddof=1)
    expected_se = np.sqrt((1.0 / k + n_test / n_train) * expected_var)
    expected_t = expected_mean / expected_se

    assert mean_d == pytest.approx(expected_mean)
    assert var_d == pytest.approx(expected_var)
    assert se == pytest.approx(expected_se)
    assert t_stat == pytest.approx(expected_t)
    assert df == k - 1
    assert 0.0 <= p_val <= 1.0


def test_smaller_n_train_inflates_se_and_increases_p():
    """Shrinking n_train (same n_test, same diffs -- e.g. a low label
    fraction f) must inflate the correction term 1/k + n_test/n_train,
    hence se, hence the corrected p-value -- never the reverse."""
    diffs = np.array([0.02, 0.03, 0.01, 0.025, 0.015])
    n_test = 1500.0

    _, _, se_big_train, _, p_big_train, _ = corrected_resampled_ttest(diffs, 5000.0, n_test)
    _, _, se_small_train, _, p_small_train, _ = corrected_resampled_ttest(diffs, 250.0, n_test)

    assert se_small_train > se_big_train
    assert p_small_train > p_big_train


def test_zero_variance_diffs_gives_nan_t_and_p_not_a_crash():
    diffs = np.zeros(5)
    mean_d, var_d, se, t_stat, p_val, df = corrected_resampled_ttest(diffs, 100.0, 20.0)
    assert mean_d == 0.0
    assert se == 0.0
    assert np.isnan(t_stat)
    assert np.isnan(p_val)


# ── paired_comparison ───────────────────────────────────────────────────────

def test_paired_comparison_reports_mean_ci_plain_and_corrected_p():
    diffs = np.array([0.02, 0.03, 0.01, 0.025, 0.015])
    row = paired_comparison(diffs, n_train=5000.0, n_test=1500.0,
                             comparison="A vs B", metric="Macro F1")
    assert row["mean_diff"] == pytest.approx(diffs.mean())
    assert row["ci_lo"] < row["mean_diff"] < row["ci_hi"]
    assert 0.0 <= row["p"] <= 1.0
    assert 0.0 <= row["p_uncorrected"] <= 1.0
    # NB-corrected SE is always >= the uncorrected (1/k-only) SE, since the
    # correction term strictly adds a non-negative n_test/n_train piece --
    # so the corrected test is never MORE significant than the plain one.
    assert row["p"] >= row["p_uncorrected"] - 1e-12


def test_paired_comparison_ci_always_contains_mean_diff():
    """ci_lo/ci_hi are built as mean_diff +/- t_crit*se with t_crit =
    t.ppf(0.975, df) > 0 for any df >= 1 and se >= 0 by construction, so
    the CI must bracket mean_diff by construction -- for any diffs/
    n_train/n_test, never just the one example checked elsewhere."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        diffs = rng.normal(0, rng.uniform(0.001, 0.2), size=5)
        n_train = rng.uniform(10, 10000)
        n_test = rng.uniform(10, 10000)
        row = paired_comparison(diffs, n_train, n_test, "c", "m")
        assert row["ci_lo"] <= row["mean_diff"] <= row["ci_hi"]


def test_paired_comparison_ci_degenerate_case_still_brackets_mean():
    # se == 0 (all diffs identical) -- ci_lo == ci_hi == mean_diff exactly.
    diffs = np.full(5, 0.02)
    row = paired_comparison(diffs, n_train=4.0, n_test=1.0, comparison="c", metric="m")
    assert row["ci_lo"] == pytest.approx(row["mean_diff"])
    assert row["ci_hi"] == pytest.approx(row["mean_diff"])


def test_paired_comparison_uncorrected_p_ignores_n_train_n_test():
    """p_uncorrected (the plain paired t-test) must be identical regardless
    of n_train/n_test -- only the corrected `p`/`se_corr` depend on them."""
    diffs = np.array([0.02, 0.03, 0.01, 0.025, 0.015])
    row_a = paired_comparison(diffs, n_train=5000.0, n_test=1500.0, comparison="c", metric="m")
    row_b = paired_comparison(diffs, n_train=50.0, n_test=1500.0, comparison="c", metric="m")
    assert row_a["p_uncorrected"] == pytest.approx(row_b["p_uncorrected"])
    assert row_a["p"] != pytest.approx(row_b["p"])


# ── holm_correction ──────────────────────────────────────────────────────────

def test_holm_correction_matches_textbook_example():
    # p = [0.01, 0.02, 0.03, 0.04] is a commonly-cited worked example:
    # sorted factors are [4, 3, 2, 1] -> [0.04, 0.06, 0.06, 0.06] (running max).
    pvals = [0.01, 0.02, 0.03, 0.04]
    adjusted = holm_correction(pvals)
    np.testing.assert_allclose(adjusted, [0.04, 0.06, 0.06, 0.06])


def test_holm_correction_preserves_input_order():
    # Same four p-values, shuffled -- adjusted output must still line up
    # with the ORIGINAL (unsorted) input order, not the sorted order.
    pvals = [0.04, 0.01, 0.03, 0.02]
    adjusted = holm_correction(pvals)
    np.testing.assert_allclose(adjusted, [0.06, 0.04, 0.06, 0.06])


def test_holm_correction_never_decreases_a_pvalue():
    rng = np.random.default_rng(0)
    pvals = rng.uniform(0, 1, size=20)
    adjusted = holm_correction(pvals)
    assert np.all(adjusted >= pvals - 1e-12)


def test_holm_correction_is_monotonic_in_rank():
    """The adjusted p-value of a smaller raw p-value must never exceed
    that of a larger one -- Holm's own consistency requirement."""
    pvals = np.array([0.001, 0.2, 0.05, 0.4, 0.03])
    adjusted = holm_correction(pvals)
    order = np.argsort(pvals)
    sorted_adjusted = adjusted[order]
    assert np.all(np.diff(sorted_adjusted) >= -1e-12)


def test_holm_correction_clips_to_one():
    pvals = [0.9, 0.95, 0.99]
    adjusted = holm_correction(pvals)
    assert np.all(adjusted <= 1.0)


def test_holm_correction_single_pvalue_unchanged():
    adjusted = holm_correction([0.03])
    np.testing.assert_allclose(adjusted, [0.03])


def test_holm_correction_nan_passthrough_and_excluded_from_family_size():
    # The NaN must come back as NaN, AND must not count toward m (family
    # size) -- i.e. the two real p-values here are corrected as a family
    # of 2 (factors [2, 1]), not 3.
    pvals = [0.01, np.nan, 0.03]
    adjusted = holm_correction(pvals)
    assert np.isnan(adjusted[1])
    np.testing.assert_allclose([adjusted[0], adjusted[2]], [0.02, 0.03])


def test_holm_correction_all_nan():
    adjusted = holm_correction([np.nan, np.nan])
    assert np.all(np.isnan(adjusted))


def test_holm_correction_empty():
    adjusted = holm_correction([])
    assert len(adjusted) == 0
