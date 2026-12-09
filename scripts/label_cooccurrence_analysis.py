"""
label_cooccurrence_analysis.py — Is "FRI & FRII, not Hybrid" (group B) a real
morphological subgroup, or just inconsistently-labelled hybrids?

Background
----------
Horton et al. (2025) give each LoTSS source up to 5 "initial" labels
(FRI, FRII, Hybrid, Spiral, Relaxed double) plus 15 "morphology"/"environment"
labels. Sources carrying both FRI and FRII without Hybrid (group B) are an
odd case: are they annotated inconsistently (effectively hybrids that one
annotator didn't tag as such), or do their morphology/environment labels
look different from true FRI-FRII-Hybrid sources (group D), i.e. do they
behave like a genuine third class?

This script never re-derives the paper's filtered sample: it loads
data/preprocessed/lotss/labels_filtered.npy directly, the same file used in
notebooks/data_exploration.ipynb (7596 sources, already redshift-filtered
and with the 11 zero-variance cutouts removed upstream).

Groups (defined only from the FRI/FRII/Hybrid columns; see suplat.data.label_sets):
    A: FRI & Hybrid,  not FRII    (expected n ~ 104)
    B: FRI & FRII,    not Hybrid  (expected n ~ 49)   <- the group under test
    C: FRII & Hybrid, not FRI     (expected n ~ 70)
    D: FRI & FRII & Hybrid        (expected n ~ 297)
    E: FRI only  (pure initial-tier label, reference "textbook" FRI)
    F: FRII only (pure initial-tier label, reference "textbook" FRII)

Analysis
--------
1. Count / fraction / 95% Wilson score interval for each of the 15
   morphology+environment labels, in each of the 6 groups.
2. Main test, B vs D: per-label Fisher's exact test (odds ratio + p-value),
   Holm-corrected across the 15 labels. If B's morphology/environment
   profile is statistically indistinguishable from D's, that supports
   "B = inconsistently-labelled hybrids". If several labels differ sharply,
   that supports "B = a real subgroup".
3. Secondary, B vs E and B vs F: same test, to see whether B's profile
   instead resembles a pure FRI or FRII source.
4. Zero-label counts: how many sources in B / D carry none of the 15
   morphology+environment labels (reported both for the 11-column
   "morphology" tier alone, and for all 15 morphology+environment columns,
   since the task wording is ambiguous between the two).

Outputs (written to outputs/dataset_analysis/label_cooccurrence/, nothing
in the repo is modified):
    label_cooccurrence_fractions_tests.csv  - one row per label: counts,
        fractions, Wilson CIs for A-F, and odds ratio / p / p_holm for
        B-vs-D, B-vs-E, B-vs-F.
    label_cooccurrence_table.tex            - booktabs, A&A-style table of
        fractions for groups A-D only (the paper-relevant comparison).
    label_cooccurrence_barplot.pdf          - grouped bar chart, one cluster
        of bars per label, one bar per group (A-F), Wilson error bars.
    label_cooccurrence_summary.txt          - plain-text verdict: which
        labels (if any) survive Holm correction for B vs D, and a one-line
        interpretation, with an explicit statistical-power caveat for B
        (n ~ 49).

Usage:
    source .venv/bin/activate
    python scripts/label_cooccurrence_analysis.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

# Canonical label column order / display names live in src/suplat, not here —
# reuse them rather than re-typing the 20-label list.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import LABEL_COLS, ALL_CLASS_NAMES, LABEL_SETS


# ── Paths ─────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = REPO_ROOT / "data" / "preprocessed" / "lotss" / "labels_filtered.npy"


# ── Column bookkeeping ───────────────────────────────────────────────────────

# Initial tier: cols 0-4 = FRI, FRII, Hybrids, Spirals, Relaxed doubles.
COL_FRI, COL_FRII, COL_HYBRID = 0, 1, 2

# The 15 labels under test: morphology (cols 5-15, 11 labels) + environment
# (cols 16-19, 4 labels). Kept as two sub-ranges too, for the "zero
# morphology labels" count in step 4, where "morphology" has the stricter,
# codebase-standard meaning of cols 5-15 only (LABEL_SETS["morphology"]).
MORPHOLOGY_COLS = LABEL_SETS["morphology"]              # cols 5-15  (11 labels)
ENVIRONMENT_COLS = LABEL_SETS["environment"]             # cols 16-19 (4 labels)
MORPH_ENV_COLS = MORPHOLOGY_COLS + ENVIRONMENT_COLS       # cols 5-19  (15 labels)

MORPH_ENV_KEYS = [LABEL_COLS[i] for i in MORPH_ENV_COLS]        # e.g. "cshaped"
MORPH_ENV_NAMES = [ALL_CLASS_NAMES[i] for i in MORPH_ENV_COLS]  # e.g. "C-curv"


# ── Colour palette ───────────────────────────────────────────────────────────
# Colour-blind-safe Okabe & Ito (2008) palette, same family already used for
# the 5 initial classes in notebooks/classification.ipynb (_TRAJ_CLASS_COLOR).
# E and F are literally "pure FRI" / "pure FRII", so they reuse that exact
# FRI/FRII colour; A-D get the remaining four colours in the same palette.
GROUP_COLOR = {
    "A": "#F0E442",  # yellow
    "B": "#0072B2",  # blue      <- group under test
    "C": "#D55E00",  # vermillion
    "D": "#000000",  # black
    "E": "#E69F00",  # orange    (matches FRI in _TRAJ_CLASS_COLOR)
    "F": "#56B4E9",  # sky blue  (matches FRII in _TRAJ_CLASS_COLOR)
}

GROUP_DESC = {
    "A": "FRI & Hybrid, not FRII",
    "B": "FRI & FRII, not Hybrid",
    "C": "FRII & Hybrid, not FRI",
    "D": "FRI & FRII & Hybrid",
    "E": "FRI only (pure initial label)",
    "F": "FRII only (pure initial label)",
}
GROUP_ORDER = ["A", "B", "C", "D", "E", "F"]

# Expected sizes from the task spec — a guard so a silent change in the
# filtered sample (e.g. re-running preprocessing) is caught immediately
# instead of producing quietly-wrong statistics.
EXPECTED_N = {"A": 104, "B": 49, "C": 70, "D": 297}


# ── Statistics helpers ───────────────────────────────────────────────────────

def wilson_interval(k: int, n: int, z: float = 1.959963984540054):
    """95% Wilson score interval for a binomial proportion k/n.

    Preferred over the naive normal-approximation interval here because
    several of our groups/labels have small n or k close to 0 (e.g. group B,
    n=49), where the naive interval can extend below 0 or above 1.
    Returns (fraction, lo, hi); all three are NaN if n == 0.
    """
    if n == 0:
        return np.nan, np.nan, np.nan
    phat = k / n
    denom = 1.0 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / denom
    margin = (z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))) / denom
    # Clamp to [0, phat] / [phat, 1] rather than [0, 1]: algebraically
    # lo <= phat <= hi always, but floating-point rounding can leave lo a
    # few ulps above 0 when k=0 (or hi a few ulps below 1 when k=n), which
    # then makes (phat - lo) or (hi - phat) a tiny *negative* number —
    # fatal for matplotlib's errorbar(yerr=...). Clamping against phat
    # itself (not just 0/1) guarantees non-negative error-bar lengths.
    lo = min(phat, max(0.0, centre - margin))
    hi = max(phat, min(1.0, centre + margin))
    return phat, lo, hi


def holm_correction(pvals):
    """Holm step-down correction (family-wise, less conservative than
    plain Bonferroni but still controls the family-wise error rate).

    adjusted_p[i] = max over all j ranked <= i of (m - rank_j) * p[j],
    then enforced to be non-decreasing and capped at 1.
    """
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)                 # smallest p-value first
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):         # rank = 0 for smallest p
        candidate = (m - rank) * pvals[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def fisher_vs(mask1: np.ndarray, mask2: np.ndarray, labels: np.ndarray, holm_label: str):
    """Per-label Fisher's exact test + Holm correction for mask1 vs mask2.

    Returns a DataFrame with one row per label in MORPH_ENV_COLS:
    n/k for each side, odds ratio, raw p-value, and Holm-adjusted p-value
    (corrected across all 15 labels tested here, i.e. one family of tests
    per group-pair comparison).
    """
    n1, n2 = int(mask1.sum()), int(mask2.sum())
    rows = []
    for col, key, name in zip(MORPH_ENV_COLS, MORPH_ENV_KEYS, MORPH_ENV_NAMES):
        k1 = int(labels[mask1, col].sum())
        k2 = int(labels[mask2, col].sum())
        # 2x2 table: rows = group1/group2, cols = label-present/label-absent.
        table = [[k1, n1 - k1], [k2, n2 - k2]]
        odds_ratio, p = fisher_exact(table)
        rows.append({
            "label_key": key, "label_name": name,
            "n1": n1, "k1": k1, "n2": n2, "k2": k2,
            "odds_ratio": odds_ratio, "p_value": p,
        })
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_correction(df["p_value"].values)
    df["significant_holm"] = df["p_holm"] < 0.05
    # Prefix columns with the comparison name (e.g. "BvD_odds_ratio") so
    # several comparisons can be merged side by side later.
    df = df.rename(columns={
        c: f"{holm_label}_{c}" for c in df.columns if c not in ("label_key", "label_name")
    })
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Test whether group B (FRI & FRII, not Hybrid) is a real "
                    "morphological subgroup or inconsistently-labelled hybrids.")
    parser.add_argument("--labels-path", default=str(LABELS_PATH),
                        help="Path to labels_filtered.npy (default: repo's paper sample).")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "dataset_analysis" / "label_cooccurrence"),
                        help="Output directory (created if missing).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load the paper's filtered sample (7596 sources, int8, 20 label cols) ──
    labels = np.load(args.labels_path)
    print(f"Loaded labels: shape={labels.shape}, dtype={labels.dtype}, from {args.labels_path}")
    assert labels.shape[1] == 20, f"expected 20 label columns, got {labels.shape[1]}"

    fri = labels[:, COL_FRI].astype(bool)
    frii = labels[:, COL_FRII].astype(bool)
    hybrid = labels[:, COL_HYBRID].astype(bool)

    # Groups A-D: combinations of the 3 initial-tier columns FRI/FRII/Hybrid.
    groups = {
        "A": fri & hybrid & ~frii,              # FRI & Hybrid, not FRII
        "B": fri & frii & ~hybrid,               # FRI & FRII, not Hybrid  <- under test
        "C": frii & hybrid & ~fri,               # FRII & Hybrid, not FRI
        "D": fri & frii & hybrid,                # FRI & FRII & Hybrid
    }
    # Reference groups E/F: "pure" single-label sources in the initial tier
    # (exactly one of the 5 initial-tier labels set), restricted to FRI/FRII.
    # This mirrors LABEL_SETS["initial_pure"]'s row filter (used elsewhere in
    # the repo, e.g. the "Single-class" column of Table 1 in Horton et al.).
    initial_tier = labels[:, LABEL_SETS["initial"]]      # cols 0-4
    is_pure_initial = initial_tier.sum(axis=1) == 1
    groups["E"] = is_pure_initial & fri          # FRI only
    groups["F"] = is_pure_initial & frii          # FRII only

    # ── Print group sizes and check against the task's expected values ───────
    print("\nGroup sizes:")
    for g in GROUP_ORDER:
        n = int(groups[g].sum())
        print(f"  {g} ({GROUP_DESC[g]}): n = {n}")

    mismatches = [g for g, n_exp in EXPECTED_N.items() if int(groups[g].sum()) != n_exp]
    if mismatches:
        print("\nERROR: group size(s) do not match the expected values from the task spec:")
        for g in mismatches:
            print(f"  {g}: got {int(groups[g].sum())}, expected {EXPECTED_N[g]}")
        print("Stopping — re-check the filtered sample / label columns before proceeding.")
        sys.exit(1)
    print("\nAll group sizes match the expected values — proceeding.")

    # ── Step 1: count / fraction / Wilson CI per label, per group ────────────
    frac_rows = []
    for col, key, name in zip(MORPH_ENV_COLS, MORPH_ENV_KEYS, MORPH_ENV_NAMES):
        row = {"label_key": key, "label_name": name}
        for g in GROUP_ORDER:
            mask = groups[g]
            n = int(mask.sum())
            k = int(labels[mask, col].sum())
            frac, lo, hi = wilson_interval(k, n)
            row[f"{g}_n"] = n
            row[f"{g}_k"] = k
            row[f"{g}_frac"] = frac
            row[f"{g}_ci_lo"] = lo
            row[f"{g}_ci_hi"] = hi
        frac_rows.append(row)
    frac_df = pd.DataFrame(frac_rows)

    # ── Step 2: main comparison, B vs D (Fisher exact + Holm over 15 labels) ──
    bvd_df = fisher_vs(groups["B"], groups["D"], labels, "BvD")

    # ── Step 3: secondary comparisons, B vs E and B vs F ──────────────────────
    bve_df = fisher_vs(groups["B"], groups["E"], labels, "BvE")
    bvf_df = fisher_vs(groups["B"], groups["F"], labels, "BvF")

    # Merge everything into one wide table, one row per label.
    full_df = frac_df.merge(bvd_df, on=["label_key", "label_name"]) \
                       .merge(bve_df, on=["label_key", "label_name"]) \
                       .merge(bvf_df, on=["label_key", "label_name"])

    csv_path = out_dir / "label_cooccurrence_fractions_tests.csv"
    full_df.to_csv(csv_path, index=False)
    print(f"\nSaved → {csv_path}")

    # ── Step 4: zero-label counts for B and D ─────────────────────────────────
    # Reported two ways because "morphology" is ambiguous in the task prompt:
    # the codebase's strict sense (cols 5-15, 11 labels, LABEL_SETS["morphology"])
    # vs. the full 15-label morphology+environment set used in the test above.
    zero_counts = {}
    for g in ("B", "D"):
        mask = groups[g]
        zero_morph_only = int((labels[np.ix_(mask, MORPHOLOGY_COLS)].sum(axis=1) == 0).sum())
        zero_morph_env = int((labels[np.ix_(mask, MORPH_ENV_COLS)].sum(axis=1) == 0).sum())
        zero_counts[g] = (zero_morph_only, zero_morph_env)
        print(f"\nGroup {g}: {zero_morph_only}/{int(mask.sum())} sources have zero of the "
              f"11 morphology-tier labels; {zero_morph_env}/{int(mask.sum())} have zero of "
              f"all 15 morphology+environment labels.")

    # ── LaTeX table (booktabs, A&A style), fractions for groups A-D only ─────
    # Matches the booktabs convention already used for Table 1 in
    # notebooks/data_exploration.ipynb (label_counts.tex).
    tex_lines = [
        r"\begin{table}",
        r"\centering",
        r"\caption{Fraction of sources carrying each morphology/environment label, "
        r"for the four FRI/FRII/Hybrid combination groups A--D (see text for "
        r"definitions). Counts in parentheses are the number of sources out of "
        r"the group total ($n_A=104$, $n_B=49$, $n_C=70$, $n_D=297$).}",
        r"\label{tab:label_cooccurrence}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Label & A & B & C & D \\",
        r"\midrule",
    ]
    for _, row in full_df.iterrows():
        cells = []
        for g in ("A", "B", "C", "D"):
            pct = 100.0 * row[f"{g}_frac"]
            cells.append(f"{pct:.1f}\\% ({int(row[f'{g}_k'])})")
        tex_lines.append(f"{row['label_name']} & " + " & ".join(cells) + r" \\")
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\tablefoot{Fractions with exact counts for the FRI/FRII/Hybrid "
        r"combination groups A (FRI \& Hybrid, not FRII), B (FRI \& FRII, not "
        r"Hybrid), C (FRII \& Hybrid, not FRI) and D (FRI \& FRII \& Hybrid). "
        r"See label\_cooccurrence\_fractions\_tests.csv for 95\% Wilson "
        r"intervals and B-vs-D Fisher exact tests (Holm-corrected over 15 labels).}",
        r"\end{table}",
    ]
    tex_path = out_dir / "label_cooccurrence_table.tex"
    tex_path.write_text("\n".join(tex_lines))
    print(f"Saved → {tex_path}")

    # ── Figure: grouped bar chart, fractions with Wilson error bars, A-F ──────
    fig, ax = plt.subplots(figsize=(22, 7))
    n_groups = len(GROUP_ORDER)
    bar_width = 0.8 / n_groups
    x = np.arange(len(MORPH_ENV_NAMES))
    for i, g in enumerate(GROUP_ORDER):
        fracs = full_df[f"{g}_frac"].values
        lo = full_df[f"{g}_ci_lo"].values
        hi = full_df[f"{g}_ci_hi"].values
        # errorbar wants distances from the bar top, not absolute bounds.
        yerr = np.vstack([fracs - lo, hi - fracs])
        offset = (i - (n_groups - 1) / 2) * bar_width
        ax.bar(x + offset, fracs, width=bar_width, color=GROUP_COLOR[g],
               label=f"{g}: {GROUP_DESC[g]} (n={int(groups[g].sum())})")
        ax.errorbar(x + offset, fracs, yerr=yerr, fmt="none", ecolor="black",
                     elinewidth=0.8, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(MORPH_ENV_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fraction of group with label")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title("Morphology/environment label fractions by FRI/FRII/Hybrid "
                 "combination group (error bars: 95% Wilson interval)")
    fig.tight_layout()
    fig_path = out_dir / "label_cooccurrence_barplot.pdf"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {fig_path}")

    # ── Plain-text summary ────────────────────────────────────────────────────
    summary_lines = []
    summary_lines.append("Label co-occurrence analysis: group B (FRI & FRII, not Hybrid)")
    summary_lines.append("=" * 72)
    summary_lines.append(f"Group sizes: A=104, B=49, C=70, D=297, E=1890 (FRI only), F=4214 (FRII only).")
    summary_lines.append("")

    sig_bvd = bvd_df[bvd_df["BvD_significant_holm"]]["label_name"].tolist()
    sig_bve = bve_df[bve_df["BvE_significant_holm"]]["label_name"].tolist()
    sig_bvf = bvf_df[bvf_df["BvF_significant_holm"]]["label_name"].tolist()

    summary_lines.append("B vs D (main comparison), labels significant after Holm correction "
                         "(p_holm < 0.05):")
    summary_lines.append(f"  {sig_bvd if sig_bvd else 'none'}")
    summary_lines.append("B vs E (pure FRI), labels significant after Holm correction:")
    summary_lines.append(f"  {sig_bve if sig_bve else 'none'}")
    summary_lines.append("B vs F (pure FRII), labels significant after Holm correction:")
    summary_lines.append(f"  {sig_bvf if sig_bvf else 'none'}")
    summary_lines.append("")

    summary_lines.append(f"Zero-label counts: group B has {zero_counts['B'][0]}/49 sources with "
                         f"none of the 11 morphology-tier labels ({zero_counts['B'][1]}/49 with "
                         f"none of all 15 morphology+environment labels); group D has "
                         f"{zero_counts['D'][0]}/297 ({zero_counts['D'][1]}/297 for all 15).")
    summary_lines.append("")

    summary_lines.append("STATISTICAL POWER CAVEAT: group B has only n=49 sources. With this "
                         "sample size, Fisher's exact test (even before Holm correction) has "
                         "limited power to detect anything but large effect sizes "
                         "(odds ratios roughly >=3-4) for labels with low base rates. A label "
                         "with no significant p_holm here is NOT evidence that B and D have "
                         "the same true rate for that label -- it may simply reflect low power, "
                         "not equality. Interpret absence of significance as 'inconclusive', "
                         "not 'confirmed similar'.")
    summary_lines.append("")

    if sig_bvd:
        interp = ("One or more labels differ significantly between B and D after Holm "
                 "correction, which is evidence (within the limits above) that B is not "
                 "simply a noisy relabelling of D and may reflect a distinct morphological "
                 "profile.")
    else:
        interp = ("No label survives Holm correction for B vs D, which is consistent with "
                 "(but, given the power caveat above, does not prove) B being "
                 "inconsistently-labelled hybrids rather than a distinct morphological class.")
    summary_lines.append(interp)

    summary_path = out_dir / "label_cooccurrence_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(f"Saved → {summary_path}")

    print("\n" + "\n".join(summary_lines))


if __name__ == "__main__":
    main()
