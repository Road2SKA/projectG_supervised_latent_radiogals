"""
plot_encoder_vs_projection_nested.py — nested-CV sibling of
plot_encoder_vs_projection.py: same dumbbell-plot layout (one row of
panels, one panel per metric, grey Encoder / blue Projection marker + 68%
interval per model), but NOT reading input_comparison.csv -- nested's
`scripts/summarise_production_seed2.py --layout nested` never calls
write_input_comparison_csv() (see that script's main_nested(): it writes
long.csv/means.csv/paired.csv/table_nested_<task>.tex only), so there is
no production_nested_seed2_pbn/summary/input_comparison.csv at all.

Instead, this reconstructs the SAME per-(model, input, metric) mean + 68%
percentile interval directly from long.csv -- which, unlike v2's
pre-filtered-to-one-input rows, already carries explicit `encoder` AND
`projection` rows per (task, model, sw, f, fold) (see
summarise_production_seed2.py's module docstring, "model is parsed out of
the group name ... both inputs are always present as parallel groups").
Grouping/statistic match write_input_comparison_csv()'s "per_input" rows
exactly: _fold_interval() (mean, p16, p84 across the 5 folds) imported
directly from summarise_production_seed2.py (read-only import, that file
is not modified) rather than reimplemented, so the numbers are guaranteed
identical to what a (not-yet-written) write_input_comparison_csv_nested()
would produce for the same cell.

No paired "projection vs encoder" significance test here -- v2's version
reads that straight out of input_comparison.csv's "paired" rows, which
need Appendix-B's paired_comparison() machinery re-run over long.csv's raw
per-fold values; out of scope for this dumbbell plot and not attempted
here (TODO if ever needed: mirror write_input_comparison_csv()'s "paired
stats: projection vs encoder" block against long.csv rows the same way
this script already mirrors the "per_input" block).

--byol-subdir is accepted for interface consistency with the other
scripts/*_nested.py siblings but UNUSED here -- this script only ever
reads the already-aggregated long.csv, never touches BYOL embeddings
directly.

CPU only (matplotlib + pandas, no training). Never run against real data
in this session -- see tests/test_plot_encoder_vs_projection_nested.py
for behaviour verified against a fake tree.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.display_names import DISPLAY_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarise_production_seed2 import MEAN_STD_METRICS, _fold_interval  # noqa: E402

_MODEL_ORDER = ["linear", "mlp256", "mlp512x256", "knn", "rf"]
_MODEL_DISPLAY = DISPLAY_NAMES

_METRICS = MEAN_STD_METRICS
_METRIC_TITLES = {
    "test_accuracy": "Accuracy", "test_macro_f1": "F$_1$", "test_precision": "Precision",
    "test_recall": "Recall", "test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC",
    "test_ece": "ECE (inverted)",
}

_INPUT_COLOR = {"encoder": "#888888", "projection": "#1f77b4"}
_INPUT_MARKER = {"encoder": "o", "projection": "^"}
_INPUT_LABEL = {"encoder": "Encoder", "projection": "Projection"}


def build_per_input_data(long_df, task, sw, f):
    """Reconstructs write_input_comparison_csv()'s "per_input" rows
    directly from long.csv -- {(model, input, metric): (mean, lo, hi)}.
    Only (task, sw, f) cells with a complete 5-fold set contribute (missing
    folds are dropped from the interval, matching _fold_interval()'s own
    n<2 fallback, never erroring)."""
    cell = long_df[(long_df["task"] == task) & (long_df["sw"] == sw) & (long_df["f"] == f)
                   & (long_df["model"].isin(_MODEL_ORDER)) & (long_df["input"].isin(("encoder", "projection")))]

    data = {}
    for (model, input_value), group in cell.groupby(["model", "input"]):
        for metric in _METRICS:
            vals = group[metric].to_numpy(dtype=np.float64)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            mean, lo, hi = _fold_interval(vals)
            data[(model, input_value, metric)] = (mean, lo, hi)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-dir", default="production_nested_seed2_pbn",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory whose "
                          "summary/long.csv to plot from (default: production_nested_seed2_pbn).")
    ap.add_argument("--byol-subdir", default="byol_preciseBN",
                     help="Unused by this script (long.csv never touches BYOL embeddings "
                          "directly) -- accepted for CLI consistency with the other "
                          "scripts/*_nested.py siblings only.")
    ap.add_argument("--task", default="wsup", help="Task to plot (default: wsup).")
    ap.add_argument("--sw", type=float, default=0.0,
                     help="sw value to plot (default: 0.0, matching plot_encoder_vs_projection.py).")
    ap.add_argument("--f", type=float, default=1.0, help="f value to plot (default: 1.0).")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        raise SystemExit("ERROR: PERSIST_DIR environment variable is not set.")
    summary_dir = Path(persist_dir) / "outputs" / args.prod_dir / "summary"
    long_csv_path = summary_dir / "long.csv"
    if not long_csv_path.exists():
        raise SystemExit(f"ERROR: {long_csv_path} not found -- run "
                          "scripts/summarise_production_seed2.py --layout nested first.")

    long_df = pd.read_csv(long_csv_path)
    data = build_per_input_data(long_df, args.task, args.sw, args.f)
    if not data:
        raise SystemExit(f"ERROR: no rows for task={args.task} sw={args.sw} f={args.f} "
                          f"in {long_csv_path} -- nothing to plot.")

    # Height scales with the number of y-axis rows (model entries) so adding
    # KNN/RF doesn't crowd the original 3-head layout.
    fig_height = 3.4 * len(_MODEL_ORDER) / 3
    fig, axes = plt.subplots(1, len(_METRICS), figsize=(17.5, fig_height), sharey=True,
                              gridspec_kw={"wspace": 0.0})
    for ax, metric in zip(axes, _METRICS):
        for i, model in enumerate(_MODEL_ORDER):
            for input_value in ("encoder", "projection"):
                entry = data.get((model, input_value, metric))
                if entry is None:
                    continue
                mean, lo, hi = entry
                if not np.isfinite(mean):
                    continue
                xerr = [[max(mean - lo, 0.0)], [max(hi - mean, 0.0)]]
                ax.errorbar(mean, i, xerr=xerr, fmt=_INPUT_MARKER[input_value],
                            color=_INPUT_COLOR[input_value], capsize=3, markersize=6, zorder=2)
        ax.set_yticks(range(len(_MODEL_ORDER)))
        if metric == _METRICS[0]:
            ax.set_yticklabels([_MODEL_DISPLAY[m] for m in _MODEL_ORDER], fontsize=16)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(_METRIC_TITLES[metric], fontsize=16)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=14)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))
        if metric == "test_ece":
            ax.invert_xaxis()

    handles = [
        axes[0].errorbar([], [], xerr=[[0.0], [0.0]], fmt=_INPUT_MARKER[input_value],
                          color=_INPUT_COLOR[input_value], capsize=3, markersize=6,
                          label=_INPUT_LABEL[input_value])
        for input_value in ("encoder", "projection")
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.08), ncol=2,
               fontsize=14, framealpha=0.85)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.subplots_adjust(wspace=0.0)

    out_path = summary_dir / f"encoder_vs_projection_dumbbell_{args.task}_sw{args.sw:g}_f{args.f:g}.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved -> {out_path}  (size {fig.get_size_inches()} in)")


if __name__ == "__main__":
    main()
