"""
plot_forest_seed2_nested.py — nested-CV sibling of plot_forest_seed2.py:
same forest-plot layout (two panels, one row per classifier x {Macro + 5
classes}), reading scripts/summarise_production_seed2.py's `--layout
nested` paired.csv instead of the v2 one.

Why this can't be a pure path-rename of plot_forest_seed2.py: nested's
paired.csv uses a GENERAL comparison-string family (every group vs
Supervised at the same f; every sw>0 vs sw=0 for the same group/input/f --
see write_paired_csv_nested()'s own docstring), not v2's one comparison
fixed at w_sup=0.1 vs 0/Supervised:
    vs Supervised:  f"{DISPLAY_NAMES[model]} ({input}, sw={sw:g}, f={f:g}) vs Supervised"
    vs sw=0:        f"{DISPLAY_NAMES[model]} ({input}, f={f:g}): sw={sw:g} vs sw=0"
so --task/--input/--sw/--f select WHICH single comparison point to plot
(default: task=wsup, input=encoder, sw=0.1, f=1 -- the same comparison
point plot_forest_seed2.py always plotted, just expressed in nested's
terms). The "metric" values themselves ("Macro F1", "F1 (<class>)") are
unchanged between v2 and nested (_ordered_fold_metrics() is shared), so
_row_from()/_fmt_p()/_draw_panel() below are copied verbatim.

--byol-subdir is accepted for interface consistency with the other
scripts/*_nested.py siblings but UNUSED here -- this script only ever
reads the already-aggregated paired.csv, never touches BYOL embeddings
directly.

CPU only (matplotlib + pandas, no training). Never run against real data
in this session -- see tests/test_plot_forest_seed2_nested.py for
behaviour verified against a fake tree.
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


def nested_comparison_strings(model_key, input_, sw, f):
    """The two comparison strings write_paired_csv_nested() writes for one
    (model, input, sw, f) cell -- see module docstring."""
    display = DISPLAY_NAMES[model_key]
    vs_sup = f"{display} ({input_}, sw={sw:g}, f={f:g}) vs Supervised"
    vs_sw0 = f"{display} ({input_}, f={f:g}): sw={sw:g} vs sw=0"
    return vs_sw0, vs_sup


def _lookup(df, clf_key, row_name, input_, sw, f, vs_supervised):
    """Find the (classifier, row_name) row in `df` for one panel, for the
    nested comparison-string family. Returns None if that row is absent.

    KNOWN AMBIGUITY (schema gap, not introduced here): write_paired_csv_nested()'s
    comparison string has no "task" component at all -- only model/input/sw/f
    -- so two DIFFERENT tasks sharing the same (model, input, sw, f) (e.g.
    "wsup" and "fri_vs_frii" both at sw=0.1/f=1/encoder) produce IDENTICAL
    comparison strings, and paired.csv carries no "task" column to
    disambiguate by after the fact. If that ever actually collides on the
    same metric name too (plausible for "Macro F1" and "F1 (FRI)"/"F1
    (FRII)", which exist under both label sets), this raises rather than
    silently picking .iloc[0] -- fixing the root cause would mean adding a
    task-qualified comparison string to summarise_production_seed2.py,
    which this preparation work is not allowed to touch."""
    met = "Macro F1" if row_name == "Macro" else f"F1 ({row_name})"
    vs_sw0, vs_sup = nested_comparison_strings(clf_key, input_, sw, f)
    comp = vs_sup if vs_supervised else vs_sw0
    sel = df[(df["comparison"] == comp) & (df["metric"] == met)]
    if sel.empty:
        return None
    if len(sel) > 1:
        raise ValueError(
            f"AMBIGUOUS paired.csv row: comparison={comp!r} metric={met!r} matches "
            f"{len(sel)} rows (expected exactly 1) -- see _lookup()'s docstring for "
            "why this can happen (no task column to disambiguate).")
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


def build_forest_data(df, input_, sw, f):
    """Returns (data_w0, data_sup): {(clf_display, row_name): row_or_None}
    dicts for the two panels, at one (input, sw, f) comparison point."""
    data_w0, data_sup = {}, {}
    for clf_key, clf_display in zip(_CLF_KEYS, _CLF_ORDER):
        for row_name in _ROW_NAMES:
            left = _lookup(df, clf_key, row_name, input_, sw, f, vs_supervised=False)
            right = _lookup(df, clf_key, row_name, input_, sw, f, vs_supervised=True)
            if left is None:
                print(f"  WARNING forest plot [vs sw=0]: no row for {clf_display} / {row_name} "
                      "-- left panel row left empty")
            if right is None:
                print(f"  WARNING forest plot [vs Supervised]: no row for {clf_display} / {row_name} "
                      "-- right panel row left empty")
            data_w0[(clf_display, row_name)] = left
            data_sup[(clf_display, row_name)] = right
    return data_w0, data_sup


def row_layout():
    """Row y-positions: 6 rows per classifier group, 1-row gap between groups."""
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
    return ys, group_top_y


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-dir", default="production_nested_seed2_pbn",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory whose "
                          "summary/paired.csv to plot (default: production_nested_seed2_pbn).")
    ap.add_argument("--byol-subdir", default="byol_preciseBN",
                     help="Unused by this script (paired.csv never touches BYOL embeddings "
                          "directly) -- accepted for CLI consistency with the other "
                          "scripts/*_nested.py siblings only.")
    ap.add_argument("--task", default="wsup",
                     help="Label only, used in the output filename -- paired.csv's comparison "
                          "string has no task column to actually filter by (see _lookup()'s "
                          "docstring); the (input, sw, f) combination alone selects the row.")
    ap.add_argument("--input", default="encoder", choices=["encoder", "projection"],
                     help="Input whose comparison to plot (default: encoder).")
    ap.add_argument("--sw", type=float, default=0.1,
                     help="sw value for the 'vs sw=0'/'vs Supervised' comparison (default: 0.1).")
    ap.add_argument("--f", type=float, default=1.0,
                     help="f value for the comparison (default: 1.0).")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        raise SystemExit("ERROR: PERSIST_DIR environment variable is not set.")
    summary_dir = Path(persist_dir) / "outputs" / args.prod_dir / "summary"
    paired_csv = summary_dir / "paired.csv"
    if not paired_csv.exists():
        raise SystemExit(f"ERROR: {paired_csv} not found -- run "
                          "scripts/summarise_production_seed2.py --layout nested first.")

    df = pd.read_csv(paired_csv)
    df["diffs"] = df["diffs"].apply(json.loads)

    data_w0, data_sup = build_forest_data(df, args.input, args.sw, args.f)
    ys, group_top_y = row_layout()

    height = 0.22 * (max(ys) + 2) + 0.6
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    _draw_panel(ax_l, data_w0, ys, group_top_y,
                rf"sw={args.sw:g} vs 0 ({args.input}, f={args.f:g})", show_row_labels=True)
    _draw_panel(ax_r, data_sup, ys, group_top_y,
                rf"sw={args.sw:g} ({args.input}, f={args.f:g}) vs Supervised", show_row_labels=False)
    fig.tight_layout()

    out_path = summary_dir / f"paired_comparisons_forest_{args.task}_{args.input}_sw{args.sw:g}_f{args.f:g}.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved -> {out_path}  (size {fig.get_size_inches()} in)")


if __name__ == "__main__":
    main()
