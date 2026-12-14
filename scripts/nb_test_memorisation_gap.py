"""
nb_test_memorisation_gap.py — Nadeau-Bengio corrected resampled paired
t-test on the memorisation gap (issue 4: earlystop_final vs. a size-
matched train_final subsample, per scripts/diagnose_train_test_overfit.py's
"test 3"), per sw value.

Reuses src/suplat/eval/paired_stats.py's `corrected_resampled_ttest` --
found by searching src/suplat/eval/ first, per instruction; it already
implements the exact Nadeau & Bengio (2003) formula requested here
(t = mean(d) / sqrt((1/K + n_test/n_train) * var(d, ddof=1)), df = K-1)
and is the same function backing the paper's Appendix B table, so this
script does not re-derive the core math, only adds the one-sided p-value
and the 95% CI the two-sided-only return doesn't include.

Input: outputs/dataset_analysis/train_test_overfit/overfit_diag_per_fold.csv,
columns t3_earlystop_within (earlystop_final nDCG@10) and
t3_train_matched_mean (train_final nDCG@10, size-matched to earlystop_final
-- NOT the t1_* columns, which are size-matched to the TEST pool instead).

d_k = train_matched_k - earlystop_k, for the 5 outer folds, per sw.

n_train / n_test: the OUTER cross-validation fold sizes (NOT the inner
labelled-pool sizes in overfit_diag_per_fold.csv's own n_train_final/
n_earlystop_final/n_test columns, which describe a different, size-matched
sub-sampling pool) -- read from outputs/data_splits/2/cross_val_<fold>/
{train_idx,test_idx}.npy, averaged over the 5 folds since they differ
slightly (7596 total sources doesn't divide evenly by 5).

Usage:
  python scripts/nb_test_memorisation_gap.py

Output:
  outputs/dataset_analysis/train_test_overfit/overfit_nb_test.csv
  (one row per sw) + a printed table.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as _t_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from suplat.eval.paired_stats import corrected_resampled_ttest  # noqa: E402

DEFAULT_PER_FOLD_CSV = ROOT / "outputs/dataset_analysis/train_test_overfit/overfit_diag_per_fold.csv"
DEFAULT_OUT_CSV = ROOT / "outputs/dataset_analysis/train_test_overfit/overfit_nb_test.csv"
DEFAULT_SPLITS_ROOT = ROOT / "outputs/data_splits/2"
N_FOLDS = 5


def outer_fold_sizes(splits_root=DEFAULT_SPLITS_ROOT, n_folds=N_FOLDS):
    """Mean outer-fold train/test split sizes across the n_folds CV folds
    (the whole-dataset train_idx.npy/test_idx.npy split, not the inner
    labelled-pool sizes used for size-matching inside the diagnostic)."""
    n_train, n_test = [], []
    for fold in range(n_folds):
        fold_dir = splits_root / f"cross_val_{fold}"
        n_train.append(len(np.load(fold_dir / "train_idx.npy")))
        n_test.append(len(np.load(fold_dir / "test_idx.npy")))
    return float(np.mean(n_train)), float(np.mean(n_test))


def nb_test_one_sw(diffs, n_train, n_test):
    """One row of Nadeau-Bengio statistics for a single sw's 5 fold-wise
    differences: mean, corrected SE, t, df, one-sided p (H1: d>0), two-
    sided p, and a 95% CI for mean(d) built from the same corrected SE."""
    mean_d, var_d, se, t_stat, p_two_sided, df = corrected_resampled_ttest(diffs, n_train, n_test)
    if se == 0.0:
        return dict(mean_d=mean_d, se_corr=se, t=t_stat, df=df,
                    p_one_sided=float("nan"), p_two_sided=p_two_sided,
                    ci_lo=float("nan"), ci_hi=float("nan"))
    p_one_sided = float(_t_dist.sf(t_stat, df))        # H1: d > 0 (memorisation)
    t_crit = float(_t_dist.ppf(0.975, df))
    ci_lo = mean_d - t_crit * se
    ci_hi = mean_d + t_crit * se
    return dict(mean_d=mean_d, se_corr=se, t=t_stat, df=df,
                p_one_sided=p_one_sided, p_two_sided=p_two_sided,
                ci_lo=ci_lo, ci_hi=ci_hi)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-fold-csv", type=Path, default=DEFAULT_PER_FOLD_CSV)
    ap.add_argument("--splits-root", type=Path, default=DEFAULT_SPLITS_ROOT)
    ap.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    args = ap.parse_args()

    per_fold = pd.read_csv(args.per_fold_csv)
    n_train, n_test = outer_fold_sizes(args.splits_root)
    print(f"Outer-fold sizes used (mean over {N_FOLDS} folds, from {args.splits_root}): "
          f"n_train={n_train:g}  n_test={n_test:g}")

    rows = []
    for sw, g in per_fold.groupby("sw"):
        g = g.sort_values("fold")
        assert len(g) == N_FOLDS, f"sw={sw}: expected {N_FOLDS} folds, got {len(g)}"
        diffs = (g["t3_train_matched_mean"] - g["t3_earlystop_within"]).to_numpy()
        row = nb_test_one_sw(diffs, n_train, n_test)
        row["sw"] = float(sw)
        row["n_folds"] = len(g)
        rows.append(row)

    out_df = pd.DataFrame(rows)[["sw", "n_folds", "mean_d", "se_corr", "t", "df",
                                  "p_one_sided", "p_two_sided", "ci_lo", "ci_hi"]]
    out_df["n_train_used"] = n_train
    out_df["n_test_used"] = n_test

    pd.set_option("display.width", 140)
    print()
    print(out_df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()
