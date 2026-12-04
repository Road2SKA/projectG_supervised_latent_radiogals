"""
plot_forest_seed2.py — v2 forest plot of the Appendix-B paired comparisons
(scripts/summarise_production_seed2.py's paired.csv), same layout/styling as
notebooks/classification.ipynb's "4.4 Paired Significance Tests" forest-plot
cell (id "s54forestplot01") -- two panels sharing one row layout (one row per
classifier x {Macro + 5 classes}), left panel "w_sup=0.1 vs 0", right panel
"vs Supervised". No stats are recomputed here; this only reads mean_diff/
ci_lo/ci_hi/p_pos/n_pos/diffs straight out of paired.csv, exactly as the
notebook cell reads them straight out of `_df_tests`.

Three classifier groups here (vs. the notebook's Linear probe/MLP/LogReg):
Linear probe, MLP1, MLP2 -- matching
src/suplat/display_names.py's DISPLAY_NAMES (shared with
scripts/summarise_production_seed2.py's MODEL_DISPLAY, which is what the
"comparison" strings written into paired.csv embed).

Row order (Macro first, then classes by test support) reuses the notebook's
own ordering (FRII > FRI > Hybrids > Relaxed doubles > Spirals) -- same
dataset/label set (initial_pure), so the same class-imbalance ordering
applies; paired.csv itself carries no per-class support counts to
reconstruct this standalone.

CPU only (matplotlib + pandas, no training).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.display_names import DISPLAY_NAMES

_CLF_KEYS = ["linear", "mlp256", "mlp512x256"]
_CLF_ORDER = [DISPLAY_NAMES[k] for k in _CLF_KEYS]
_CLF_COLOR = dict(zip(_CLF_ORDER, ["#2ca02c", "#ff7f0e", "#1f77b4"]))
_CLF_MARKER = dict(zip(_CLF_ORDER, ["^", "o", "D"]))

# Per-classifier row order: Macro first, then classes ordered by test
# support (see module docstring).
_ROW_NAMES = ["Macro", "FRII", "FRI", "Hybrids", "Relaxed doubles", "Spirals"]
_ROW_KEYS = [(clf, name) for clf in _CLF_ORDER for name in _ROW_NAMES]


def _row_from(df_row):
    """Pull the plotting quantities straight from one paired.csv row."""
    return dict(mean=df_row["mean_diff"], lo=df_row["ci_lo"], hi=df_row["ci_hi"],
                p_pos=df_row["p_pos"], n_plus=int(df_row["n_pos"]), diffs=np.array(df_row["diffs"]))


def _lookup(df, clf, row_name, vs_supervised):
    """Find the (classifier, row_name) row in `df` for one panel. Returns
    None if that row is absent. Unlike the notebook's `_df_tests` (which
    uses a distinct "(per class)"-suffixed comparison string for per-class
    rows), scripts/summarise_production_seed2.py's paired.csv uses the SAME
    comparison string for a (classifier, sw-pair)'s Macro F1 and per-class
    F1 rows -- only `metric` distinguishes them -- so `comp` doesn't depend
    on `row_name` here."""
    met = "Macro F1" if row_name == "Macro" else f"F1 ({row_name})"
    comp = (f"{clf} (w_sup=0.1) vs Supervised" if vs_supervised
            else f"{clf}: w_sup=0.1 vs w_sup=0")
    sel = df[(df["comparison"] == comp) & (df["metric"] == met)]
    if sel.empty:
        return None
    return _row_from(sel.iloc[0])


def _fmt_p(p):
    if p > 0.995:
        return ">0.99"
    if p < 0.005:
        return "<0.01"
    return f"{p:.2f}"


def _draw_panel(ax, data, ys, group_top_y, title, show_row_labels):
    """Draw one forest-plot panel, using the shared `ys` row layout so the
    two panels' rows line up regardless of which rows happen to have data."""
    ax.axvline(0.0, color="0.5", lw=0.8, ls="--", zorder=0)
    xvals = []
    for (clf, name), y in zip(_ROW_KEYS, ys):
        r = data[(clf, name)]
        if r is None:
            continue
        col = _CLF_COLOR[clf]
        mk = _CLF_MARKER[clf]
        msz = 34 if name == "Macro" else 22   # Macro row: slightly larger marker
        ax.scatter(r["diffs"], np.full(len(r["diffs"]), y),
                   color=col, s=10, alpha=0.5, zorder=1, edgecolors="none")
        ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.1, zorder=2)
        ax.scatter([r["mean"]], [y], color=col, marker=mk, s=msz,
                   edgecolors="black", linewidths=0.5, zorder=3)
        ax.text(1.02, y, _fmt_p(r["p_pos"]), transform=ax.get_yaxis_transform(),
                fontsize=8, va="center", ha="left")
        xvals += [r["lo"], r["hi"]]

    # Thin separators centred in the gap between consecutive classifier groups
    for clf in _CLF_ORDER[1:]:
        ax.axhline(group_top_y[clf] + 1.0, color="0.8", lw=0.5, zorder=0)

    # "P(Delta>0)" column header, above the top row
    ax.text(1.02, max(ys) + 1.1, r"$P(\Delta\!>\!0)$", transform=ax.get_yaxis_transform(),
            fontsize=8, va="bottom", ha="left", fontweight="bold")

    ax.set_yticks(ys)
    if show_row_labels:
        ax.set_yticklabels([name for _, name in _ROW_KEYS], fontsize=8)
        for lbl, (clf, name) in zip(ax.get_yticklabels(), _ROW_KEYS):
            if name == "Macro":
                lbl.set_fontweight("bold")   # Macro row: bold label too
        # Classifier group name, bold, above each group's top row
        for clf in _CLF_ORDER:
            ax.text(-0.42, group_top_y[clf] + 0.75, clf, fontweight="bold",
                    fontsize=8.5, ha="left", va="bottom", transform=ax.get_yaxis_transform())
    else:
        ax.tick_params(labelleft=False, left=False)

    ax.set_ylim(min(ys) - 0.8, max(ys) + 1.6)
    ax.set_xlabel(r"$\Delta$F$_1$", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if xvals:
        pad = 0.08 * (max(xvals) - min(xvals) + 1e-9)
        ax.set_xlim(min(xvals) - pad, max(xvals) + pad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-dir", default="production_seed2_v2",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory whose "
                          "summary/paired.csv to plot (default: production_seed2_v2).")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        raise SystemExit("ERROR: PERSIST_DIR environment variable is not set.")
    summary_dir = Path(persist_dir) / "outputs" / args.prod_dir / "summary"
    paired_csv = summary_dir / "paired.csv"
    if not paired_csv.exists():
        raise SystemExit(f"ERROR: {paired_csv} not found -- run "
                          "scripts/summarise_production_seed2.py first.")

    df = pd.read_csv(paired_csv)
    df["diffs"] = df["diffs"].apply(json.loads)

    data_w0, data_sup = {}, {}
    for clf, name in _ROW_KEYS:
        left = _lookup(df, clf, name, vs_supervised=False)
        right = _lookup(df, clf, name, vs_supervised=True)
        if left is None:
            print(f"  WARNING forest plot [vs w_sup=0]: no row for {clf} / {name} "
                  "-- left panel row left empty")
        if right is None:
            print(f"  WARNING forest plot [vs Supervised]: no row for {clf} / {name} "
                  "-- right panel row left empty")
        data_w0[(clf, name)] = left
        data_sup[(clf, name)] = right

    # Row y-positions: 6 rows per classifier group, 1-row gap between groups.
    ys = []
    group_top_y = {}
    y = float(len(_ROW_NAMES) * len(_CLF_ORDER) + len(_CLF_ORDER) - 2)
    for gi, clf in enumerate(_CLF_ORDER):
        if gi > 0:
            y -= 1.0   # 1-row gap between classifier groups
        group_top_y[clf] = y
        for _ in _ROW_NAMES:
            ys.append(y)
            y -= 1.0

    height = 0.22 * (max(ys) + 2) + 0.6
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    _draw_panel(ax_l, data_w0, ys, group_top_y, r"$w_{\rm sup}=0.1$ vs 0", show_row_labels=True)
    _draw_panel(ax_r, data_sup, ys, group_top_y,
                r"LI-BYOL ($w_{\rm sup}=0.1$) vs Supervised", show_row_labels=False)
    fig.tight_layout()

    out_path = summary_dir / "paired_comparisons_forest.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved -> {out_path}  (size {fig.get_size_inches()} in)")


if __name__ == "__main__":
    main()
