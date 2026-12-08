"""
paired_stats.py — corrected resampled t-test for paired k-fold CV comparisons
(Nadeau & Bengio, 2003), with the one-sided P(Delta>0) reading of Benavoli
et al. (2017). This is a line-for-line port of the statistics in
notebooks/classification.ipynb's "4.4 Paired Significance Tests" cell
(id "s54codecell01": `_corrected_resampled_ttest` + the stats block inside
`_add_comparison`) -- the same formula backing the paper's Appendix B table
and Fig. B.1 forest plot. See scripts/sanity_check_paired_stats.py for a
reproduction check against that notebook's own saved per-fold inputs.

An ordinary paired t-test assumes the k per-fold differences are
independent, but CV folds share overlapping training data, which deflates
the naive variance estimate and inflates the false-positive rate. The
correction below inflates the standard error by (1/k + n_test/n_train)
instead of just (1/k), accounting for that train-set overlap between folds.
"""

import numpy as np
from scipy.stats import t as _t_dist
from scipy.stats import wilcoxon as _wilcoxon


def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold paired
    differences `diffs` (array-like, length k).

    Returns (mean_d, var_d, se, t_stat, p_val, df):
      mean_d: mean fold-wise difference.
      var_d:  sample variance across folds (ddof=1).
      se:     corrected standard error -- sqrt((1/k + n_test/n_train) * var_d).
              Returned (not just t/p) so callers can derive a CI and a
              one-sided P(Delta>0) from the exact same SE used here.
      t_stat: mean_d / se (nan if se == 0).
      p_val:  two-sided p-value, 2 * sf(|t_stat|, df).
      df:     k - 1.
    """
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)                                   # number of folds
    mean_d = float(diffs.mean())                      # mean fold-wise difference
    var_d  = float(diffs.var(ddof=1))                  # sample variance across folds
    correction = 1.0 / k + n_test / n_train            # Nadeau & Bengio correction term
    se = float(np.sqrt(correction * var_d))            # corrected SE, reused for CI / P(Delta>0)
    df = k - 1                                         # degrees of freedom
    if se == 0.0:
        return mean_d, var_d, se, float("nan"), float("nan"), df
    t_stat = mean_d / se
    p_val  = float(2.0 * _t_dist.sf(abs(t_stat), df))  # two-sided p-value
    return mean_d, var_d, se, t_stat, p_val, df


def paired_comparison(diffs, n_train, n_test, comparison, metric):
    """One full row of paired-comparison statistics for `diffs` (per-fold
    paired differences, e.g. metric_a - metric_b for each fold), in the same
    shape as notebooks/classification.ipynb's `_s54_rows` entries:
      comparison, metric, diffs, mean_diff, std_diff, se_corr, ci_lo, ci_hi,
      n_pos, p_pos, t, p, df
    plus `p_uncorrected`: the ordinary (uncorrected) paired-t two-sided
    p-value -- same mean_d but se = sqrt(var_d / k) (no Nadeau-Bengio
    inflation). For reference only; never used for significance/Holm
    correction, which should always go through `p` (the corrected test).

    Also `p_wilcoxon`: the two-sided Wilcoxon signed-rank p-value on the
    same `diffs` (scipy.stats.wilcoxon, exact method for small/tie-free
    samples) -- a distribution-free complement to the parametric t-test
    above, not a replacement for it. With k=5 folds the smallest attainable
    two-sided exact p-value is 0.0625 (2/32 of the sign/rank permutations),
    so a non-significant p_wilcoxon at this fold count is expected and not
    informative on its own -- report alongside `p`, not instead of it. NaN
    if every diff is exactly zero (nothing to rank).
    """
    diffs = np.asarray(diffs, dtype=float)
    mean_d, var_d, se, t_stat, p_val, df = corrected_resampled_ttest(diffs, n_train, n_test)

    # 95% interval from the same corrected SE as the t-test (df = k - 1).
    t_crit = float(_t_dist.ppf(0.975, df))
    ci_lo = mean_d - t_crit * se
    ci_hi = mean_d + t_crit * se

    # Number of folds with Delta > 0 (sign-count, independent of the t-test).
    n_pos = int((diffs > 0).sum())

    # One-sided P(Delta>0): flat-prior reading of the t-statistic (Benavoli et al. 2017).
    p_pos = (float(_t_dist.cdf(mean_d / se, df)) if se > 0
             else (1.0 if mean_d > 0 else 0.0))

    # Uncorrected paired t-test, for reference only -- see docstring.
    k = len(diffs)
    se_uncorrected = float(np.sqrt(var_d / k))
    if se_uncorrected > 0:
        p_uncorrected = float(2.0 * _t_dist.sf(abs(mean_d / se_uncorrected), df))
    else:
        p_uncorrected = float("nan")

    if np.all(diffs == 0.0):
        # Nothing to rank -- every fold tied exactly. scipy.stats.wilcoxon's
        # behaviour here is version-dependent (older: raises ValueError;
        # some versions: emits a RuntimeWarning and returns a meaningless
        # 1.0/nan via a 0/0 z-score) -- checked explicitly up front rather
        # than relying on either.
        p_wilcoxon = float("nan")
    else:
        try:
            p_wilcoxon = float(_wilcoxon(diffs).pvalue)
        except ValueError:
            p_wilcoxon = float("nan")

    return dict(
        comparison=comparison, metric=metric, diffs=diffs,
        mean_diff=mean_d, std_diff=float(np.sqrt(var_d)),
        se_corr=se, ci_lo=ci_lo, ci_hi=ci_hi, n_pos=n_pos, p_pos=p_pos,
        t=t_stat, p=p_val, df=df, p_uncorrected=p_uncorrected, p_wilcoxon=p_wilcoxon,
    )


def holm_correction(pvals):
    """Holm (1979) step-down Bonferroni correction over a family of
    hypotheses. `pvals` (array-like, any order) are the within-family
    p-values to correct JOINTLY -- the family boundary (which p-values get
    pooled together before sorting) is entirely the caller's choice, not
    this function's; call it once per family, never once over everything.

    Algorithm: sort ascending p(1) <= ... <= p(m); adjusted p~(i) =
    max_{j<=i} min(1, (m - j + 1) * p(j)) -- i.e. multiply the i-th
    smallest p-value by its own rank-based factor (m - i + 1), then take
    a running maximum from the smallest p-value upward so the adjusted
    sequence is non-decreasing (Holm's own monotonicity requirement --
    without it a less-significant raw p-value could end up with a SMALLER
    adjusted p-value than a more-significant one, which would make "reject
    H_i iff adjusted p_i <= alpha" an inconsistent decision rule). Returns
    an array the same length and ORDER as `pvals` (not sorted).

    NaN p-values (e.g. a tied-diffs Wilcoxon cell, or p_uncorrected with
    se==0) are passed through as NaN and excluded from both the ranking
    and the family size m -- a NaN contributes no information and must not
    silently shrink everyone else's multiplier by inflating m, nor should
    it ever come out non-NaN itself.
    """
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    adjusted = np.full(n, np.nan)
    valid = np.flatnonzero(~np.isnan(pvals))
    m = len(valid)
    if m == 0:
        return adjusted

    order = valid[np.argsort(pvals[valid])]          # ascending, valid entries only
    sorted_p = pvals[order]
    factors = m - np.arange(m)                       # m, m-1, ..., 1
    holm = np.minimum(sorted_p * factors, 1.0)
    holm = np.maximum.accumulate(holm)                # enforce non-decreasing (Holm's step-down)
    adjusted[order] = holm
    return adjusted
