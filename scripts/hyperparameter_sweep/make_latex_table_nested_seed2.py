"""
make_latex_table_nested_seed2.py — appendix LaTeX table for the nested-CV
BYOL sweep: config x fold LogReg-on-encoder validation macro F1, plus the
per-config mean across folds.

Reads score_nested_seed2.py's outputs (lr_encoder_f1_table.csv +
selection_fold<i>.json, under --scoring-dir) and writes a longtable with
one row per config, sorted by mean F1 descending. Per fold column: the
selected config's cell is bolded, and every tied config's cell (within that
fold's TIE_TOLERANCE, selected config included) gets $^\\dagger$ appended —
same bold/dagger convention as summarise_grid_seed1.py's write_full_table().
Bold and dagger are both per-CELL here (selection/ties are computed
independently per fold), unlike summarise_grid_seed1.py where they're
per-row for a single split.

Additionally reads select_v1_nested_seed2.py's selection_v1_fold<i>.json
(if present) and marks that fold's v1-restricted (VICReg-ON-only) selected
config's cell with $^\\ddagger$ — VICReg is fixed ON as a design choice
(see claude/handover-nested-cv.md item 6), so this is the choice actually
used downstream. The two markers never collide in practice (the
all-32-config selected config is a VICReg-off config in every fold so far),
but are independent either way: a cell can show bold+$\\dagger$ (overall
selection/tie), $\\ddagger$ (v1-restricted selection), both, or neither.

Usage:
    python scripts/hyperparameter_sweep/make_latex_table_nested_seed2.py
    python scripts/hyperparameter_sweep/make_latex_table_nested_seed2.py \\
        --scoring-dir outputs/hyperparameter_tuning_nested_seed2/scoring \\
        --out outputs/hyperparameter_tuning_nested_seed2/scoring/table_lr_encoder_f1.tex
"""

import argparse
import csv
import json
from pathlib import Path


def fmt_run_name(name):
    r"""run_name -> LaTeX-safe display text (escape underscores)."""
    return name.replace("_", r"\_")


def _bold(s):
    return rf"\textbf{{{s}}}"


def load_table(scoring_dir):
    """run_name -> {fold: f1 or None}, from lr_encoder_f1_table.csv."""
    path = scoring_dir / "lr_encoder_f1_table.csv"
    rows = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fold_cols = [c for c in reader.fieldnames if c.startswith("fold_")]
        for row in reader:
            run_name = row["run_name"]
            rows[run_name] = {}
            for c in fold_cols:
                fold = int(c.split("_")[1])
                v = row[c]
                rows[run_name][fold] = float(v) if v not in ("", None) else None
    folds = sorted(int(c.split("_")[1]) for c in fold_cols)
    return rows, folds


def load_selections(scoring_dir, folds):
    """fold -> {"selected": run_name, "tied": set(run_names)}."""
    out = {}
    for fold in folds:
        path = scoring_dir / f"selection_fold{fold}.json"
        if not path.exists():
            out[fold] = None
            continue
        with open(path) as fh:
            sel = json.load(fh)
        out[fold] = {"selected": sel["selected_config"], "tied": set(sel["tied_configs"])}
    return out


def load_v1_selections(scoring_dir, folds):
    """fold -> v1-restricted selected_config (or None), from
    select_v1_nested_seed2.py's selection_v1_fold<i>.json. Missing files
    (e.g. before that selection step has been run) yield None for that
    fold, not an error -- this marker is additive/optional."""
    out = {}
    for fold in folds:
        path = scoring_dir / f"selection_v1_fold{fold}.json"
        if not path.exists():
            out[fold] = None
            continue
        with open(path) as fh:
            sel = json.load(fh)
        out[fold] = sel["selected_config"]
    return out


def build_table(rows, folds, selections, v1_selections):
    """run_name -> (per-fold cell strings, mean)."""
    out = {}
    for run_name, f1_by_fold in rows.items():
        values = [f1_by_fold[f] for f in folds if f1_by_fold.get(f) is not None]
        mean = sum(values) / len(values) if values else None

        cells = []
        for f in folds:
            v = f1_by_fold.get(f)
            if v is None:
                cells.append("--")
                continue
            cell = f"{v:.4f}"
            sel = selections.get(f)
            if sel and run_name in sel["tied"]:
                cell += r"$^\dagger$"
            if v1_selections.get(f) == run_name:
                cell += r"$^\ddagger$"
            if sel and run_name == sel["selected"]:
                cell = _bold(cell)
            cells.append(cell)
        out[run_name] = (cells, mean)
    return out


CAPTION = (
    r"\caption{Nested-CV BYOL hyperparameter sweep (seed-2, $w_{\rm sup}=0$): "
    r"LogReg-on-encoder validation macro-F$_1$ per configuration and outer "
    r"fold, plus the mean across folds. Per fold, the selected configuration "
    r"is in bold; $^\dagger$ marks every configuration within 0.01 of that "
    r"fold's best (the selected one included), same rule as "
    r"scripts/summarise\_grid\_seed1.py. $^\ddagger$ marks the fold's "
    r"selected configuration under the VICReg-ON-restricted (``v1'') rule "
    r"actually used downstream, applying the same selection/tie rule to "
    r"only the 16 VICReg-ON configs. Rows sorted by mean F$_1$ "
    r"descending.}"
    "\n" r"\label{tab:nested_seed2_lr_encoder_f1}"
)


def to_latex(table, folds):
    ncols = 1 + len(folds) + 1  # config + folds + mean
    colspec = "l" + "r" * (len(folds) + 1)
    header = "Config & " + " & ".join(f"Fold {f}" for f in folds) + r" & Mean \\"

    lines = [
        r"\begin{longtab}",  # aa.cls: longtable requires this wrapper (fails raw in two-column mode)
        rf"\begin{{longtable}}{{{colspec}}}",
        CAPTION + r"\\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endfirsthead",
        rf"    \multicolumn{{{ncols}}}{{l}}{{\textit{{(continued)}}}} \\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endhead",
        r"    \midrule",
        rf"    \multicolumn{{{ncols}}}{{r}}{{\textit{{continued on next page}}}} \\",
        r"    \endfoot",
        r"    \bottomrule",
        r"    \endlastfoot",
    ]

    ordered = sorted(table.items(), key=lambda kv: (kv[1][1] is None, -(kv[1][1] or 0)))
    for run_name, (cells, mean) in ordered:
        mean_str = f"{mean:.4f}" if mean is not None else "--"
        lines.append(f"    {fmt_run_name(run_name)} & " + " & ".join(cells) + f" & {mean_str} \\\\")

    lines.append(r"\end{longtable}")
    lines.append(r"\end{longtab}")
    return "\n".join(lines) + "\n"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scoring-dir", type=Path,
                     default=Path("outputs/hyperparameter_tuning_nested_seed2/scoring"))
    ap.add_argument("--out", type=Path, default=None,
                     help="default: <scoring-dir>/table_lr_encoder_f1.tex")
    return ap.parse_args()


def main():
    args = parse_args()
    out_path = args.out or (args.scoring_dir / "table_lr_encoder_f1.tex")

    rows, folds = load_table(args.scoring_dir)
    selections = load_selections(args.scoring_dir, folds)
    v1_selections = load_v1_selections(args.scoring_dir, folds)
    table = build_table(rows, folds, selections, v1_selections)
    tex = to_latex(table, folds)

    out_path.write_text(tex)
    print(f"Wrote {out_path} ({len(table)} configs x {len(folds)} folds)")


if __name__ == "__main__":
    main()
