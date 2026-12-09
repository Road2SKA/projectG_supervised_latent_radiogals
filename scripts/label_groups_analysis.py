"""
label_groups_analysis.py — Extends label_cooccurrence_analysis.py to all six
FRI/FRII/Hybrid combination groups shown in
figures/label_combination_examples.pdf, plus two more groups (environment
label "Unknown", and sources with no labels at all), and adds tests that do
NOT depend on the human annotators' labels at all (catalogue/image
properties, and BYOL latent-space geometry at w_sup=0).

This script does not re-derive the paper's filtered sample, and does not
duplicate the statistical machinery already written in
label_cooccurrence_analysis.py: wilson_interval() and holm_correction() are
imported from there, not re-implemented. The 6-line group-mask construction
(fri/frii/hybrid boolean combinations) IS reproduced here, extended to the
two new groups G/H — that one piece of logic lives as local variables inside
label_cooccurrence_analysis.main() rather than an importable function, so
there was no way to import it without modifying that file (which the task
constraints forbid).

Groups (same sample: data/preprocessed/lotss/labels_filtered.npy, 7596
sources, int8, 20 label columns):
    A: FRI & Hybrid,  not FRII    (n = 104)
    B: FRI & FRII,    not Hybrid  (n = 49)
    C: FRII & Hybrid, not FRI     (n = 70)
    D: FRI & FRII & Hybrid        (n = 297)
    E: FRI only  (no other initial-tier label)     (n = 1890)
    F: FRII only (no other initial-tier label)     (n = 4214)
    G: environment label "Unknown" (col 19)         (n = 99)
    H: no labels at all (all 20 columns zero)        (n = 128)

Part 1 — label co-occurrence (groups A-G; H is all-zero by definition, so
    every label test on H would be degenerate and is skipped here):
  1. Count / fraction / 95% Wilson interval for each label NOT used to
     define the group (see DEFINER_COLS below for exactly which columns
     that excludes per group).
  2. Fisher's exact tests (odds ratio + 95% CI + p + Holm-corrected p):
       - A, B, C each vs D
       - A, B, C, D each vs E and vs F  (D vs E/F is the reference: it shows
         whether "being like D" mostly means hybrid-like or just FRII-like)
       - G vs all other sources excluding H
     Two Holm corrections are reported: p_holm_within (per pairwise
     comparison, over that comparison's own labels) and p_holm_global
     (one Holm correction over every single test run in this script,
     including the zero-label tests below). See the summary for which one
     a given claim should be read against.
  3. Fraction of sources with zero of the 15 morphology+environment labels,
     per group, with the same Fisher test for A, B, C vs D.

Part 2 — properties NOT set by annotators (all groups, including H):
  4. Catalogue properties (redshift, physical size, angular size — flux
     density is NOT in the catalogue and is skipped, see below) plus image
     noise (robust std = 1.4826 x MAD of each image's outer 10-pixel
     border). Mann-Whitney U, A/B/C/G/H each vs D/E/F, Holm-corrected
     within each pairwise comparison (over its properties), medians
     reported.
  5. BYOL latent space at w_sup=0 (sw=0.0, data_seed=2, training_seed=2,
     5-fold CV — the repo's reference checkpoint, see CONFIG in
     notebooks/classification.ipynb). Every source gets exactly one
     projection, from the fold where it was held out as test data. Cosine
     distance on L2-normalised projections.
       - Mean within-group distance, and mean distance to D/E/F, per group.
       - 10000-shuffle permutation test (B vs D, A vs D, C vs D) on the
         mean cross-group cosine distance.
       - For every source, the fraction of its 10 nearest neighbours
         (full sample) in each of D/E/F/A/B/C; group means reported.

Part 3 — visual check: thumbnail grid of every B/C/G/H source (A/D: random
    49), same colormap/preprocessing as label_combination_examples.pdf.

Nothing in the repo is modified; new outputs go to
outputs/dataset_analysis/label_groups/ (outputs/dataset_analysis/label_cooccurrence/
from the earlier script is untouched).

Usage:
    source .venv/bin/activate
    python scripts/label_groups_analysis.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu
from scipy.stats.contingency import odds_ratio as _odds_ratio
from sklearn.neighbors import NearestNeighbors

# ── Reuse, don't duplicate ───────────────────────────────────────────────────
# wilson_interval / holm_correction are the same functions used for groups
# A-F in label_cooccurrence_analysis.py; importing them (rather than
# re-implementing) is the point of "extend, don't duplicate". Running this
# script from the repo root (`python scripts/label_groups_analysis.py`) puts
# scripts/ on sys.path automatically, so the sibling import works directly.
from label_cooccurrence_analysis import (
    wilson_interval, holm_correction,
    REPO_ROOT, LABELS_PATH,
    COL_FRI, COL_FRII, COL_HYBRID,
    MORPHOLOGY_COLS, ENVIRONMENT_COLS, MORPH_ENV_COLS,
    GROUP_COLOR as _GROUP_COLOR_AF, GROUP_DESC as _GROUP_DESC_AF,
)

# Canonical label column order / display names (same source the sibling
# script uses) — needed here too since Part 1 now tests *all* 20 columns
# (varying per group), not just the fixed 15 morphology+environment ones.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import LABEL_COLS, ALL_CLASS_NAMES, LABEL_SETS


# ── Paths ─────────────────────────────────────────────────────────────────────

IMAGES_PATH = REPO_ROOT / "data" / "preprocessed" / "lotss" / "images_filtered.npy"
CATALOGUE_PATH = (REPO_ROOT / "data" / "metadata" /
                   "lotss_classifications_horton_et_al_2025_filtered.csv")

# BYOL reference checkpoint for w_sup=0 (no label supervision in training) --
# defaults, overridable via --byol-run-name/--byol-data-seed/--byol-training-seed
# (2026-12-09: moved from hardcoded constants to CLI args so this script can be
# pointed at a different backbone without editing source). Default matches the
# nested-CV seed-2 pipeline's fold-1 production backbone -- fold 1 because
# outputs/final_byol/byol_runs/<this name>/ only has cross_val_1/2/4 (the 3
# outer folds whose own v1-selection picked this exact config; folds 0/3
# picked pd128_qext_v1_wd1e-3_lrstep instead) -- see claude/handover-nested-cv.md.
# Each fold's embeddings are read from data/byol_preciseBN/ (precise-BN
# recalibrated), not data/byol/ -- see handover stage 11/12.
DEFAULT_BYOL_RUN_NAME = "pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1"
DEFAULT_BYOL_DATA_SEED = 2
DEFAULT_BYOL_TRAINING_SEED = 2
BYOL_N_FOLDS = 5


# ── Column bookkeeping ───────────────────────────────────────────────────────

COL_UNKNOWN = 19   # environment label "Unknown" — defines group G

# Okabe & Ito (2008) colour-blind-safe palette has 8 colours; A-F already use
# 6 of them (imported from label_cooccurrence_analysis). G/H take the
# remaining two.
GROUP_COLOR = dict(_GROUP_COLOR_AF)
GROUP_COLOR["G"] = "#009E73"   # bluish green
GROUP_COLOR["H"] = "#CC79A7"   # reddish purple

GROUP_DESC = dict(_GROUP_DESC_AF)
GROUP_DESC["G"] = 'Environment label "Unknown"'
GROUP_DESC["H"] = "No labels at all"

GROUP_ORDER = ["A", "B", "C", "D", "E", "F", "G", "H"]
LABEL_GROUPS = ["A", "B", "C", "D", "E", "F", "G"]   # Part 1 excludes H (trivial)

EXPECTED_N = {"A": 104, "B": 49, "C": 70, "D": 297,
              "E": 1890, "F": 4214, "G": 99, "H": 128}

# Columns that structurally define each group's membership. These are
# excluded from "labels not used to define it" testing in Part 1 — testing
# a column that is already fixed to 0 or 1 by definition would just measure
# the group definition itself, not anything new.
DEFINER_COLS = {
    "A": {COL_FRI, COL_FRII, COL_HYBRID},
    "B": {COL_FRI, COL_FRII, COL_HYBRID},
    "C": {COL_FRI, COL_FRII, COL_HYBRID},
    "D": {COL_FRI, COL_FRII, COL_HYBRID},
    "E": set(LABEL_SETS["initial"]),    # cols 0-4; "no other initial label"
    "F": set(LABEL_SETS["initial"]),
    "G": {COL_UNKNOWN},
}

ALL_COLS = list(range(20))


# ── Group construction ───────────────────────────────────────────────────────

def build_groups(labels: np.ndarray) -> dict:
    """A-H boolean membership masks, shape (7596,) each.

    A-F: same construction as label_cooccurrence_analysis.main() (not
    importable from there — it's local to that function — so reproduced
    here almost verbatim, plus the two new groups G and H).
    """
    fri = labels[:, COL_FRI].astype(bool)
    frii = labels[:, COL_FRII].astype(bool)
    hybrid = labels[:, COL_HYBRID].astype(bool)

    groups = {
        "A": fri & hybrid & ~frii,
        "B": fri & frii & ~hybrid,
        "C": frii & hybrid & ~fri,
        "D": fri & frii & hybrid,
    }
    initial_tier = labels[:, LABEL_SETS["initial"]]        # cols 0-4
    is_pure_initial = initial_tier.sum(axis=1) == 1
    groups["E"] = is_pure_initial & fri
    groups["F"] = is_pure_initial & frii

    # G: raw "Unknown" environment column. (Note: a markdown cell elsewhere
    # in the repo quotes 126 for this column from an older/aspirational
    # version of the sample; the actual labels_filtered.npy used here gives
    # 99, which is also what the task spec expects — verified directly.)
    groups["G"] = labels[:, COL_UNKNOWN].astype(bool)

    # H: sources never annotated with ANY of the 20 columns — a
    # data-completeness gap, not an annotator judgement (see the
    # data_exploration.ipynb "Unknown" vs "No labels at all" note).
    groups["H"] = labels.sum(axis=1) == 0

    return groups


# ── Statistics helpers (new; not in label_cooccurrence_analysis.py) ─────────

def odds_ratio_ci_p(table):
    """Conditional-MLE odds ratio + 95% CI (scipy.stats.contingency.odds_ratio,
    the same conditional distribution Fisher's exact test uses) plus the
    Fisher exact two-sided p-value.

    `table` is [[k1, n1-k1], [k2, n2-k2]].
    """
    or_result = _odds_ratio(table)
    odds = or_result.statistic
    ci_lo, ci_hi = or_result.confidence_interval(confidence_level=0.95)
    _, p = fisher_exact(table)
    return odds, ci_lo, ci_hi, p


def fisher_test_cols(mask1, mask2, labels, cols, comparison_name, name1, name2):
    """Per-label Fisher exact test (odds ratio + 95% CI + p + direction) for
    mask1 vs mask2, over an explicit `cols` list.

    Generalises label_cooccurrence_analysis.fisher_vs(), which hardcodes
    MORPH_ENV_COLS: here different group pairs test different numbers of
    columns (see DEFINER_COLS), so the column list must be a parameter.
    Holm correction is intentionally NOT applied inside this function — the
    caller pools every comparison's results first, so it can report both a
    within-comparison and a global-across-the-whole-run Holm correction
    from one consistent table (see Part 1 step 2 in main()).
    """
    n1, n2 = int(mask1.sum()), int(mask2.sum())
    rows = []
    for col in cols:
        key, name = LABEL_COLS[col], ALL_CLASS_NAMES[col]
        k1 = int(labels[mask1, col].sum())
        k2 = int(labels[mask2, col].sum())
        table = [[k1, n1 - k1], [k2, n2 - k2]]
        odds, ci_lo, ci_hi, p = odds_ratio_ci_p(table)
        frac1 = k1 / n1 if n1 else np.nan
        frac2 = k2 / n2 if n2 else np.nan
        if frac1 == frac2:
            direction = "equal"
        else:
            direction = f"{name1} higher" if frac1 > frac2 else f"{name2} higher"
        rows.append({
            "comparison": comparison_name, "label_key": key, "label_name": name,
            "group1": name1, "n1": n1, "k1": k1, "frac1": frac1,
            "group2": name2, "n2": n2, "k2": k2, "frac2": frac2,
            "odds_ratio": odds, "or_ci_lo": ci_lo, "or_ci_hi": ci_hi,
            "p_value": p, "direction": direction,
        })
    return pd.DataFrame(rows)


def mannwhitney_vs(mask1, mask2, values, name1, name2, prop_name):
    """Two-sided Mann-Whitney U test on a continuous property, dropping NaNs.
    Returns None if either side ends up with zero valid values."""
    x = np.asarray(values)[mask1]
    y = np.asarray(values)[mask2]
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return None
    stat, p = mannwhitneyu(x, y, alternative="two-sided")
    med1, med2 = float(np.median(x)), float(np.median(y))
    if med1 == med2:
        direction = "equal"
    else:
        direction = f"{name1} higher" if med1 > med2 else f"{name2} higher"
    return {
        "property": prop_name, "group1": name1, "n1": len(x), "median1": med1,
        "group2": name2, "n2": len(y), "median2": med2,
        "U_stat": float(stat), "p_value": float(p), "direction": direction,
    }


def group_sum(proj_norm, mask):
    return proj_norm[mask].sum(axis=0)


def mean_within_distance(proj_norm, mask):
    """Mean pairwise cosine distance among all pairs within a group.

    Uses the identity sum_{i!=j} dot(x_i,x_j) = |sum(x)|^2 - n (since each
    x_i is unit-norm, so dot(x_i,x_i)=1) to compute the mean in O(n) instead
    of O(n^2) — important for the large reference groups (E: 1890, F: 4214).
    """
    n = int(mask.sum())
    if n < 2:
        return np.nan
    s = group_sum(proj_norm, mask)
    mean_dot = (float(s @ s) - n) / (n * (n - 1))
    return 1.0 - mean_dot


def mean_cross_distance(proj_norm, mask1, mask2):
    """Mean pairwise cosine distance between two disjoint groups, via the
    same O(n) sum trick: mean_{i in G1, j in G2} dot(x_i,x_j)
    = (sum(G1) . sum(G2)) / (n1*n2)."""
    n1, n2 = int(mask1.sum()), int(mask2.sum())
    if n1 == 0 or n2 == 0:
        return np.nan
    s1, s2 = group_sum(proj_norm, mask1), group_sum(proj_norm, mask2)
    mean_dot = float(s1 @ s2) / (n1 * n2)
    return 1.0 - mean_dot


def permutation_test_cross_distance(proj_norm, mask1, mask2, n_perm=10000, seed=12345):
    """10000-shuffle permutation test on the mean cross-group cosine distance.

    Pools group1 ∪ group2, repeatedly reassigns which pooled sources count
    as "group1" (keeping the two group sizes fixed) at random, and
    recomputes the cross-group mean distance each time. If group1 and
    group2 occupy genuinely different regions of latent space, their true
    cross-distance should look unusual against this shuffled-label null
    (built entirely from the same pooled points, so it reflects only "what
    if membership were random noise"). Two-sided empirical p-value.
    """
    idx1, idx2 = np.where(mask1)[0], np.where(mask2)[0]
    n1, n2 = len(idx1), len(idx2)
    pooled = proj_norm[np.concatenate([idx1, idx2])]
    total_sum = pooled.sum(axis=0)
    n_pool = n1 + n2

    observed = mean_cross_distance(proj_norm, mask1, mask2)

    rng = np.random.default_rng(seed)
    null_stats = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n_pool)
        s1 = pooled[perm[:n1]].sum(axis=0)
        s2 = total_sum - s1                      # complement, no need to re-sum
        null_stats[i] = 1.0 - float(s1 @ s2) / (n1 * n2)

    null_mean = float(null_stats.mean())
    p = (1 + np.sum(np.abs(null_stats - null_mean) >= abs(observed - null_mean))) / (n_perm + 1)
    return {"observed": observed, "null_mean": null_mean,
            "null_std": float(null_stats.std()), "p_value": p}


def robust_std_border(img: np.ndarray, border_mask: np.ndarray) -> float:
    """1.4826 x MAD of the pixel values in `img` under `border_mask` — a
    median-based (outlier-robust) noise estimate, using the outer border of
    the image where real emission is least likely to contaminate the
    estimate."""
    vals = img[border_mask].astype(np.float64)
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    return 1.4826 * mad


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extend the A-F label co-occurrence analysis to 8 groups "
                    "(A-H) and add annotation-independent tests.")
    parser.add_argument("--labels-path", default=str(LABELS_PATH))
    parser.add_argument("--images-path", default=str(IMAGES_PATH))
    parser.add_argument("--catalogue-path", default=str(CATALOGUE_PATH))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "dataset_analysis" / "label_groups"))
    parser.add_argument("--n-perm", type=int, default=10000,
                        help="Permutation count for the latent-space tests (default 10000).")
    parser.add_argument("--byol-run-name", default=DEFAULT_BYOL_RUN_NAME,
                        help="outputs/final_byol/byol_runs/<this>/ -- the BYOL backbone used "
                             f"for the Step-5 latent-space check (default: {DEFAULT_BYOL_RUN_NAME}).")
    parser.add_argument("--byol-data-seed", type=int, default=DEFAULT_BYOL_DATA_SEED)
    parser.add_argument("--byol-training-seed", type=int, default=DEFAULT_BYOL_TRAINING_SEED)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load the paper's filtered sample (same file as label_cooccurrence_analysis.py) ─
    labels = np.load(args.labels_path)
    print(f"Loaded labels: shape={labels.shape}, dtype={labels.dtype}")
    assert labels.shape[1] == 20, f"expected 20 label columns, got {labels.shape[1]}"

    groups = build_groups(labels)

    # ── Print group sizes and hard-stop on any mismatch vs the task spec ─────
    print("\nGroup sizes:")
    for g in GROUP_ORDER:
        print(f"  {g} ({GROUP_DESC[g]}): n = {int(groups[g].sum())}")
    mismatches = [g for g, n_exp in EXPECTED_N.items() if int(groups[g].sum()) != n_exp]
    if mismatches:
        print("\nERROR: group size(s) do not match the task spec:")
        for g in mismatches:
            print(f"  {g}: got {int(groups[g].sum())}, expected {EXPECTED_N[g]}")
        sys.exit(1)
    print("\nAll group sizes match — proceeding.")

    # ════════════════════════════════════════════════════════════════════
    # PART 1 — label co-occurrence (groups A-G)
    # ════════════════════════════════════════════════════════════════════

    # ── Step 1: count/fraction/Wilson CI, per group, for labels not used to
    #    define that group (long format — different groups test different
    #    numbers of columns, so a single rectangular table isn't possible) ──
    frac_rows = []
    for g in LABEL_GROUPS:
        mask = groups[g]
        n = int(mask.sum())
        test_cols = sorted(set(ALL_COLS) - DEFINER_COLS.get(g, set()))
        for col in test_cols:
            key, name = LABEL_COLS[col], ALL_CLASS_NAMES[col]
            k = int(labels[mask, col].sum())
            frac, lo, hi = wilson_interval(k, n)
            frac_rows.append({"group": g, "label_key": key, "label_name": name,
                              "n": n, "k": k, "frac": frac, "ci_lo": lo, "ci_hi": hi})

    # Zero-morphology+environment-label fraction, every group A-H (H is
    # trivially 100% by definition but included for completeness/sanity).
    zero_mask_full = labels[:, MORPH_ENV_COLS].sum(axis=1) == 0
    for g in GROUP_ORDER:
        mask = groups[g]
        n = int(mask.sum())
        k = int((zero_mask_full & mask).sum())
        frac, lo, hi = wilson_interval(k, n)
        frac_rows.append({"group": g, "label_key": "ZERO_MORPH_ENV",
                          "label_name": "No morphology/environment label",
                          "n": n, "k": k, "frac": frac, "ci_lo": lo, "ci_hi": hi})

    frac_long_df = pd.DataFrame(frac_rows)
    frac_long_df.to_csv(out_dir / "label_fractions.csv", index=False)
    print(f"\nSaved → {out_dir / 'label_fractions.csv'}")

    # ── Step 2: Fisher exact tests across all the required comparisons ───────
    comparison_dfs = []
    for g in ("A", "B", "C"):
        cols = sorted(set(ALL_COLS) - DEFINER_COLS[g] - DEFINER_COLS["D"])
        comparison_dfs.append(fisher_test_cols(groups[g], groups["D"], labels, cols,
                                               f"{g}_vs_D", g, "D"))
    for g in ("A", "B", "C", "D"):
        for ref in ("E", "F"):
            cols = sorted(set(ALL_COLS) - DEFINER_COLS[g] - DEFINER_COLS[ref])
            comparison_dfs.append(fisher_test_cols(groups[g], groups[ref], labels, cols,
                                                   f"{g}_vs_{ref}", g, ref))
    # G vs all other sources, excluding H (H has no labels, so it would
    # trivially fail every "has label X" test and isn't a meaningful control).
    other_mask = ~groups["G"] & ~groups["H"]
    cols = sorted(set(ALL_COLS) - DEFINER_COLS["G"])
    comparison_dfs.append(fisher_test_cols(groups["G"], other_mask, labels, cols,
                                           "G_vs_other", "G", "other(excl.H)"))

    tests_df = pd.concat(comparison_dfs, ignore_index=True)

    # ── Step 3: zero-morph+env-label 2x2 Fisher tests, A/B/C vs D ─────────────
    zero_rows = []
    for g in ("A", "B", "C"):
        n1, n2 = int(groups[g].sum()), int(groups["D"].sum())
        k1 = int((zero_mask_full & groups[g]).sum())
        k2 = int((zero_mask_full & groups["D"]).sum())
        table = [[k1, n1 - k1], [k2, n2 - k2]]
        odds, ci_lo, ci_hi, p = odds_ratio_ci_p(table)
        frac1, frac2 = k1 / n1, k2 / n2
        direction = "equal" if frac1 == frac2 else (f"{g} higher" if frac1 > frac2 else "D higher")
        zero_rows.append({
            "comparison": f"{g}_vs_D_zero_labels", "label_key": "ZERO_MORPH_ENV",
            "label_name": "No morphology/environment label",
            "group1": g, "n1": n1, "k1": k1, "frac1": frac1,
            "group2": "D", "n2": n2, "k2": k2, "frac2": frac2,
            "odds_ratio": odds, "or_ci_lo": ci_lo, "or_ci_hi": ci_hi,
            "p_value": p, "direction": direction,
        })
    tests_df = pd.concat([tests_df, pd.DataFrame(zero_rows)], ignore_index=True)

    # Two Holm corrections, as requested: within each pairwise comparison
    # (over just that comparison's own labels — matches the approach used
    # for B vs D/E/F in label_cooccurrence_analysis.py) and once globally
    # over every test run in this script (more conservative; use this one
    # when making any claim that survives "look at everything we tested").
    tests_df["p_holm_within"] = np.nan
    for _, sub in tests_df.groupby("comparison"):
        tests_df.loc[sub.index, "p_holm_within"] = holm_correction(sub["p_value"].values)
    tests_df["significant_within"] = tests_df["p_holm_within"] < 0.05
    tests_df["p_holm_global"] = holm_correction(tests_df["p_value"].values)
    tests_df["significant_global"] = tests_df["p_holm_global"] < 0.05

    tests_csv_path = out_dir / "label_tests.csv"
    tests_df.to_csv(tests_csv_path, index=False)
    print(f"Saved → {tests_csv_path}  ({len(tests_df)} tests total)")

    # ── LaTeX table (booktabs, A&A style): fractions for groups A-G ──────────
    # Pivoted to one row per label (all 20, in ALL_CLASS_NAMES order), one
    # column per group; "--" where that label defines the group (untested).
    frac_pivot = frac_long_df[frac_long_df["label_key"] != "ZERO_MORPH_ENV"].pivot(
        index="label_name", columns="group", values="frac")
    k_pivot = frac_long_df[frac_long_df["label_key"] != "ZERO_MORPH_ENV"].pivot(
        index="label_name", columns="group", values="k")
    frac_pivot = frac_pivot.reindex(ALL_CLASS_NAMES)
    k_pivot = k_pivot.reindex(ALL_CLASS_NAMES)

    tex_lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Fraction of sources carrying each label, for groups A--G "
        r"(see text for definitions). ``--'' marks a label used to define "
        r"that group (untested). Counts in parentheses. "
        r"$n_A=104$, $n_B=49$, $n_C=70$, $n_D=297$, $n_E=1890$, $n_F=4214$, $n_G=99$.}",
        r"\label{tab:label_groups}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Label & A & B & C & D & E & F & G \\",
        r"\midrule",
    ]
    for label_name in ALL_CLASS_NAMES:
        cells = []
        for g in LABEL_GROUPS:
            val = frac_pivot.loc[label_name, g] if g in frac_pivot.columns else np.nan
            if pd.isna(val):
                cells.append("--")
            else:
                k = int(k_pivot.loc[label_name, g])
                cells.append(f"{100.0 * val:.1f}\\% ({k})")
        tex_lines.append(f"{label_name} & " + " & ".join(cells) + r" \\")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\tablefoot{See label\_fractions.csv for 95\% Wilson intervals and "
        r"label\_tests.csv for Fisher exact tests (odds ratio, 95\% CI, p, "
        r"Holm-corrected p, both within-comparison and global).}",
        r"\end{table*}",
    ]
    tex_path = out_dir / "label_fractions_table.tex"
    tex_path.write_text("\n".join(tex_lines))
    print(f"Saved → {tex_path}")

    # ── Figure: grouped bar chart, fractions with Wilson error bars, A-G ──────
    fig, ax = plt.subplots(figsize=(26, 8))
    n_groups = len(LABEL_GROUPS)
    bar_width = 0.8 / n_groups
    x = np.arange(len(ALL_CLASS_NAMES))
    for i, g in enumerate(LABEL_GROUPS):
        fracs = frac_pivot.reindex(columns=[g])[g].values if g in frac_pivot.columns else np.full(20, np.nan)
        sub = frac_long_df[(frac_long_df["group"] == g) & (frac_long_df["label_key"] != "ZERO_MORPH_ENV")]
        sub = sub.set_index("label_name").reindex(ALL_CLASS_NAMES)
        fracs, lo, hi = sub["frac"].values, sub["ci_lo"].values, sub["ci_hi"].values
        valid = ~np.isnan(fracs)         # skip labels that define this group
        offset = (i - (n_groups - 1) / 2) * bar_width
        yerr = np.vstack([fracs[valid] - lo[valid], hi[valid] - fracs[valid]])
        ax.bar(x[valid] + offset, fracs[valid], width=bar_width, color=GROUP_COLOR[g],
               label=f"{g}: {GROUP_DESC[g]} (n={int(groups[g].sum())})")
        ax.errorbar(x[valid] + offset, fracs[valid], yerr=yerr, fmt="none",
                     ecolor="black", elinewidth=0.7, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_CLASS_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fraction of group with label")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title("Label fractions by group (gaps = label defines the group; "
                 "error bars: 95% Wilson interval)")
    fig.tight_layout()
    fig_path = out_dir / "label_fractions_barplot.pdf"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {fig_path}")

    # ════════════════════════════════════════════════════════════════════
    # PART 2 — properties not set by annotators
    # ════════════════════════════════════════════════════════════════════

    # ── Step 4a: catalogue properties ─────────────────────────────────────────
    catalogue = pd.read_csv(args.catalogue_path)
    assert len(catalogue) == len(labels), (
        f"catalogue has {len(catalogue)} rows, labels has {len(labels)} — "
        "they must be row-aligned (same convention as notebooks/data_exploration.ipynb)")

    # Requested: redshift, flux density, physical size, angular size.
    # Flux density is NOT a column in this catalogue (columns are:
    # Source_Name, z_best, Size, angular_size, L_144, Mass_median, flag_mass,
    # the 20 label columns, and some derived combination columns). L_144 is
    # 144 MHz *luminosity*, a different physical quantity, and per the task
    # constraints is not used as a substitute — flux density is skipped.
    wanted_props = {
        "redshift": "z_best",
        "physical_size": "Size",
        "angular_size": "angular_size",
    }
    available_props = {}
    for prop_name, col_name in wanted_props.items():
        if col_name in catalogue.columns:
            available_props[prop_name] = catalogue[col_name].values.astype(np.float64)
        else:
            print(f"NOTE: catalogue column '{col_name}' not found — skipping '{prop_name}'.")
    print("NOTE: 'flux density' requested but no such column exists in the catalogue "
          "(available: " + ", ".join(catalogue.columns[:8]) + ", ...) — skipped, not substituted.")

    # ── Step 4b: image noise (outer 10-pixel border robust std) ──────────────
    images = np.load(args.images_path)
    assert images.shape[0] == len(labels), "images row count mismatch with labels"
    h_img, w_img = images.shape[1], images.shape[2]
    border_mask = np.ones((h_img, w_img), dtype=bool)
    border_mask[10:h_img - 10, 10:w_img - 10] = False
    image_noise = np.array([robust_std_border(images[i], border_mask) for i in range(len(images))])
    available_props["image_noise"] = image_noise
    print(f"Computed image noise (1.4826*MAD of outer-10px border) for {len(images)} images.")

    # ── Step 4c: Mann-Whitney U, A/B/C/G/H vs D/E/F, per property ─────────────
    prop_rows = []
    for g in ("A", "B", "C", "G", "H"):
        for ref in ("D", "E", "F"):
            for prop_name, values in available_props.items():
                r = mannwhitney_vs(groups[g], groups[ref], values, g, ref, prop_name)
                if r is not None:
                    r["comparison"] = f"{g}_vs_{ref}"
                    prop_rows.append(r)
    prop_df = pd.DataFrame(prop_rows)
    prop_df["p_holm"] = np.nan
    for _, sub in prop_df.groupby("comparison"):
        prop_df.loc[sub.index, "p_holm"] = holm_correction(sub["p_value"].values)
    prop_df["significant_holm"] = prop_df["p_holm"] < 0.05
    prop_csv_path = out_dir / "property_tests.csv"
    prop_df.to_csv(prop_csv_path, index=False)
    print(f"Saved → {prop_csv_path}")

    # ── Figure: property distributions (box plots) per group, A-H ────────────
    fig, axes = plt.subplots(1, len(available_props), figsize=(6 * len(available_props), 6))
    if len(available_props) == 1:
        axes = [axes]
    for ax, (prop_name, values) in zip(axes, available_props.items()):
        data = [values[groups[g]][~np.isnan(values[groups[g]])] for g in GROUP_ORDER]
        bp = ax.boxplot(data, labels=GROUP_ORDER, showfliers=False, patch_artist=True)
        for patch, g in zip(bp["boxes"], GROUP_ORDER):
            patch.set_facecolor(GROUP_COLOR[g])
            patch.set_alpha(0.7)
        ax.set_title(prop_name)
        ax.set_xlabel("Group")
    fig.suptitle("Catalogue/image property distributions by group (annotator-independent)")
    fig.tight_layout()
    prop_fig_path = out_dir / "property_distributions.pdf"
    fig.savefig(prop_fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {prop_fig_path}")

    # ── Step 5: BYOL latent space at w_sup=0 ──────────────────────────────────
    byol_run_dir = (REPO_ROOT / "outputs" / "final_byol" / "byol_runs" / args.byol_run_name /
                     f"data_seed_{args.byol_data_seed}" / f"training_seed_{args.byol_training_seed}")
    full_proj = None
    covered = np.zeros(len(labels), dtype=bool)
    for k in range(BYOL_N_FOLDS):
        proj_path = byol_run_dir / f"cross_val_{k}" / "data" / "byol_preciseBN" / "test_projections.npy"
        idx_path = (REPO_ROOT / "outputs" / "data_splits" / str(args.byol_data_seed) /
                    f"cross_val_{k}" / "test_idx.npy")
        if not proj_path.exists() or not idx_path.exists():
            # Expected for 2 of the 5 folds at the default backbone (folds 0/3
            # picked a different v1-selected config, pd128_qext_v1_wd1e-3_lrstep,
            # so this exact run_name has no cross_val_0/cross_val_3 at all) --
            # the analysis below proceeds on partial (~3/5 fold) coverage.
            print(f"WARNING: fold {k} projections/test_idx missing — skipping that fold "
                  "in the latent-space analysis.")
            continue
        proj_k = np.load(proj_path).astype(np.float32)   # raw BYOL projector output, NOT L2-normalised
        idx_k = np.load(idx_path)
        if full_proj is None:
            full_proj = np.full((len(labels), proj_k.shape[1]), np.nan, dtype=np.float32)
        full_proj[idx_k] = proj_k
        covered[idx_k] = True

    if full_proj is None or not covered.all():
        n_missing = len(labels) - int(covered.sum()) if full_proj is not None else len(labels)
        print(f"WARNING: {n_missing} sources have no w_sup=0 test-fold projection "
              "(missing run/fold files) — latent-space analysis (step 5) is skipped "
              "for those sources, or entirely if no projections were found at all.")
    if full_proj is not None and covered.any():
        norms = np.linalg.norm(full_proj, axis=1, keepdims=True)
        proj_norm = full_proj / np.maximum(norms, 1e-10)   # L2-normalise -> dot product = cosine sim

        # Restrict every group mask to sources that actually have a projection.
        groups_cov = {g: (groups[g] & covered) for g in GROUP_ORDER}

        # Mean within-group distance + mean distance to D/E/F, every group.
        dist_rows = []
        for g in GROUP_ORDER:
            row = {"group": g, "n": int(groups_cov[g].sum()),
                   "within_mean_cosine_dist": mean_within_distance(proj_norm, groups_cov[g])}
            for ref in ("D", "E", "F"):
                row[f"cross_to_{ref}_mean_cosine_dist"] = (
                    np.nan if g == ref else mean_cross_distance(proj_norm, groups_cov[g], groups_cov[ref]))
            dist_rows.append(row)
        dist_df = pd.DataFrame(dist_rows)
        dist_csv_path = out_dir / "latent_distances.csv"
        dist_df.to_csv(dist_csv_path, index=False)
        print(f"Saved → {dist_csv_path}")

        # Permutation tests: B vs D, A vs D, C vs D.
        perm_rows = []
        for g in ("B", "A", "C"):
            res = permutation_test_cross_distance(proj_norm, groups_cov[g], groups_cov["D"],
                                                   n_perm=args.n_perm, seed=12345)
            res["comparison"] = f"{g}_vs_D"
            perm_rows.append(res)
        perm_df = pd.DataFrame(perm_rows)[["comparison", "observed", "null_mean", "null_std", "p_value"]]
        perm_csv_path = out_dir / "permutation_tests.csv"
        perm_df.to_csv(perm_csv_path, index=False)
        print(f"Saved → {perm_csv_path}")

        # 10-NN composition, full sample, targets D/E/F/A/B/C.
        k_nn = 10
        nn_model = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean", n_jobs=-1)
        # Only sources with a projection can be queried or be neighbours.
        covered_idx = np.where(covered)[0]
        nn_model.fit(proj_norm[covered_idx])
        _, nn_local_idx = nn_model.kneighbors(proj_norm[covered_idx])
        nn_local_idx = nn_local_idx[:, 1:]                   # drop self (col 0, distance 0)
        nn_global_idx = covered_idx[nn_local_idx]             # map back to full-sample indices

        target_groups = ["D", "E", "F", "A", "B", "C"]
        comp = np.zeros((len(covered_idx), len(target_groups)))
        for j, t in enumerate(target_groups):
            comp[:, j] = groups_cov[t][nn_global_idx].mean(axis=1)

        knn_rows = []
        for q in GROUP_ORDER:
            mask_local = groups_cov[q][covered_idx]          # boolean over covered_idx order
            row = {"query_group": q, "n": int(mask_local.sum())}
            for j, t in enumerate(target_groups):
                row[f"mean_frac_nn_{t}"] = (float(comp[mask_local, j].mean())
                                            if mask_local.sum() > 0 else np.nan)
            knn_rows.append(row)
        knn_df = pd.DataFrame(knn_rows)
        knn_csv_path = out_dir / "knn_composition.csv"
        knn_df.to_csv(knn_csv_path, index=False)
        print(f"Saved → {knn_csv_path}")

        # Figure: stacked bar, 10-NN composition per query group.
        fig, ax = plt.subplots(figsize=(10, 6))
        bottom = np.zeros(len(GROUP_ORDER))
        x = np.arange(len(GROUP_ORDER))
        for t in target_groups:
            vals = knn_df[f"mean_frac_nn_{t}"].values
            ax.bar(x, vals, bottom=bottom, color=GROUP_COLOR[t], label=f"NN in {t}")
            bottom += np.nan_to_num(vals)
        ax.set_xticks(x)
        ax.set_xticklabels(GROUP_ORDER)
        ax.set_ylabel("Mean fraction of 10 nearest neighbours")
        ax.set_title("10-NN composition (BYOL w_sup=0 latent space) by query group")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        knn_fig_path = out_dir / "knn_composition_stackedbar.pdf"
        fig.savefig(knn_fig_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved → {knn_fig_path}")
    else:
        dist_df = perm_df = knn_df = None

    # ════════════════════════════════════════════════════════════════════
    # PART 3 — visual check: thumbnail grids
    # ════════════════════════════════════════════════════════════════════
    # Same colormap/preprocessing as the "Example images per label-combination
    # filter" cell in notebooks/data_exploration.ipynb (label_combination_examples.pdf):
    # cmap='viridis', origin='lower', vmin=0, vmax=255, aspect='auto'.
    rng_thumb = np.random.default_rng(42)

    def _sample_idx(group_name, max_n=49):
        idxs = np.where(groups[group_name])[0]
        if len(idxs) > max_n:
            idxs = rng_thumb.choice(idxs, size=max_n, replace=False)
        return idxs

    thumb_panels = [
        ("A (random 49 of 104)", _sample_idx("A", 49)),
        ("B (all 49)", _sample_idx("B", 10**9)),
        ("C (all 70)", _sample_idx("C", 10**9)),
        ("D (random 49 of 297)", _sample_idx("D", 49)),
        ("G (all 99)", _sample_idx("G", 10**9)),
        ("H (all 128)", _sample_idx("H", 10**9)),
    ]

    fig = plt.figure(figsize=(24, 17))
    subfigs = fig.subfigures(2, 3, wspace=0.0, hspace=0.0)
    for subfig, (title, idxs) in zip(subfigs.flat, thumb_panels):
        n = len(idxs)
        n_cols = int(np.ceil(np.sqrt(n)))
        n_rows = int(np.ceil(n / n_cols))
        axes = subfig.subplots(n_rows, n_cols)
        subfig.suptitle(f"{title}", fontsize=24)
        for i, ax in enumerate(np.atleast_1d(axes).flat):
            if i < n:
                ax.imshow(images[idxs[i]], cmap="viridis", origin="lower",
                         vmin=0, vmax=255, aspect="auto")
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])
        subfig.subplots_adjust(wspace=0.0, hspace=0.0)
    thumb_path = out_dir / "group_thumbnails.pdf"
    fig.savefig(thumb_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {thumb_path}")

    # ════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════════════
    lines = []
    lines.append("Label-group analysis: A-H (extends label_cooccurrence_analysis.py)")
    lines.append("=" * 72)
    lines.append("Group sizes: " + ", ".join(f"{g}={int(groups[g].sum())}" for g in GROUP_ORDER))
    lines.append("")
    lines.append("Correction scheme: 'p_holm_within' corrects over the labels tested "
                 "within one pairwise comparison only (same convention as "
                 "label_cooccurrence_analysis.py); 'p_holm_global' corrects over every "
                 "single Fisher test run across the whole script. Claims below use "
                 "p_holm_within unless stated otherwise; check label_tests.csv for both.")
    lines.append("")

    def _sig_labels(comp_name):
        sub = tests_df[tests_df["comparison"] == comp_name]
        return sub[sub["significant_within"]]["label_name"].tolist()

    for g, ref in [("A", "D"), ("B", "D"), ("C", "D")]:
        sig = _sig_labels(f"{g}_vs_{ref}")
        lines.append(f"Group {g} ({GROUP_DESC[g]}, n={int(groups[g].sum())}) vs {ref}: "
                    f"{len(sig)} label(s) significant after within-comparison Holm "
                    f"correction ({sig if sig else 'none'}). " +
                    ("This is evidence against '" + g + " = inconsistently-labelled hybrids'."
                     if sig else
                     "Consistent with (but, given sample size, does not prove) '" + g +
                     " = inconsistently-labelled hybrids'; treat as inconclusive, not confirmed equal."))
    sig_g = _sig_labels("G_vs_other")
    lines.append(f"Group G (Unknown environment, n=99) vs all other sources (excl. H): "
                f"{len(sig_g)} label(s) significant ({sig_g if sig_g else 'none'}).")
    lines.append("")

    lines.append("STATISTICAL POWER CAVEAT: groups B (n=49), C (n=70), G (n=99) and H "
                "(n=128) are small. Non-significant Holm-corrected results for these "
                "groups should be read as INCONCLUSIVE, not as evidence of equality with "
                "D/E/F — the tests above can only reliably detect large effect sizes at "
                "these sample sizes.")
    lines.append("")

    if dist_df is not None:
        lines.append("Latent space (w_sup=0) within-group / cross-to-D,E,F mean cosine distances:")
        for _, row in dist_df.iterrows():
            lines.append(f"  {row['group']}: within={row['within_mean_cosine_dist']:.4f}, "
                        f"to D={row['cross_to_D_mean_cosine_dist']:.4f}, "
                        f"to E={row['cross_to_E_mean_cosine_dist']:.4f}, "
                        f"to F={row['cross_to_F_mean_cosine_dist']:.4f}")
        lines.append("")
        lines.append("Permutation tests (10000 shuffles) on mean cross-distance to D:")
        for _, row in perm_df.iterrows():
            lines.append(f"  {row['comparison']}: observed={row['observed']:.4f}, "
                        f"null_mean={row['null_mean']:.4f}, p={row['p_value']:.4f}")
        lines.append("")
        lines.append("10-NN composition group means saved in knn_composition.csv / "
                    "knn_composition_stackedbar.pdf.")
    else:
        lines.append("Latent-space analysis (step 5) was skipped: no w_sup=0 projections found.")
    lines.append("")

    lines.append("Property tests (catalogue + image noise, Mann-Whitney U, Holm within "
                "each comparison): see property_tests.csv. Flux density was requested "
                "but is not a column in the catalogue, and was skipped (not substituted).")
    lines.append("")
    lines.append("Group H (no labels at all, n=128): a data-completeness gap (sources "
                "never annotated with any of the 20 columns), not an annotator judgement "
                "— distinct from group G (explicitly marked 'Unknown').")

    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"\nSaved → {summary_path}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
