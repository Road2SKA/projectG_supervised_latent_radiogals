"""
plot_encoder_vs_projection.py — v2 encoder-vs-projection dumbbell figure
(Fig. C.1), reading scripts/summarise_production_seed2.py's
input_comparison.csv ("per_input" rows, sw=0 only). Same layout as the old
notebooks/classification.ipynb dumbbell cell (id "enc_vs_proj_dumbbell_plot"):
one row of panels, one panel per metric, each panel's y-axis listing one
entry per model with a grey (Encoder) and blue (Projection) marker + 68%
interval. The y-axis entries are the 3 heads (Linear probe, MLP1, MLP2,
per src/suplat/display_names.py) plus KNN and RF (scripts/train_knn_rf.py's seed-2
production runs, jobs/sbatch_prod_knn_rf_seed2_v2.sh) -- not the old
notebook cell's frozen LR/MLP. The 68% interval is plotted as the true
asymmetric (lo, hi) from
input_comparison.csv rather than collapsed to a single symmetric width --
fold_interval()'s own docstring (notebooks/classification.ipynb) recommends
this ("Plots should use the asymmetric (lo, hi) directly instead of
collapsing to halfwidth"), which the old dumbbell cell did not actually
follow.

No stats are recomputed here -- this only reads mean/lo/hi straight out of
input_comparison.csv.

CPU only (matplotlib + pandas, no training).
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

_MODEL_ORDER = ["linear", "mlp256", "mlp512x256", "knn", "rf"]
_MODEL_DISPLAY = DISPLAY_NAMES

_METRICS = ["test_accuracy", "test_macro_f1", "test_precision", "test_recall",
            "test_roc_auc", "test_pr_auc", "test_ece"]
_METRIC_TITLES = {
    "test_accuracy": "Accuracy", "test_macro_f1": "F$_1$", "test_precision": "Precision",
    "test_recall": "Recall", "test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC",
    "test_ece": "ECE (inverted)",
}

_INPUT_COLOR = {"encoder": "#888888", "projection": "#1f77b4"}
_INPUT_MARKER = {"encoder": "o", "projection": "^"}
_INPUT_LABEL = {"encoder": "Encoder", "projection": "Projection"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-dir", default="production_seed2_v2",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory whose "
                          "summary/input_comparison.csv to plot (default: production_seed2_v2).")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        raise SystemExit("ERROR: PERSIST_DIR environment variable is not set.")
    summary_dir = Path(persist_dir) / "outputs" / args.prod_dir / "summary"
    csv_path = summary_dir / "input_comparison.csv"
    if not csv_path.exists():
        raise SystemExit(f"ERROR: {csv_path} not found -- run "
                          "scripts/summarise_production_seed2.py first.")

    df = pd.read_csv(csv_path)
    df = df[(df["row_type"] == "per_input") & (df["sw"] == 0.0)]

    data = {}  # (model, input, metric) -> (mean, lo, hi)
    for _, row in df.iterrows():
        data[(row["model"], row["input"], row["metric"])] = (row["mean"], row["lo"], row["hi"])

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

    out_path = summary_dir / "encoder_vs_projection_dumbbell.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved -> {out_path}  (size {fig.get_size_inches()} in)")


if __name__ == "__main__":
    main()
