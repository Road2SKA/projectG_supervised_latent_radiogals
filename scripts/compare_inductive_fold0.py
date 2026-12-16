"""
compare_inductive_fold0.py -- compares the completed inductive-mode fold-0
pipeline (outputs/inductive/final_classifiers/summary/long.csv) against the
transductive nested-CV pipeline's own fold 0 (outputs/final_classifiers/
summary/long.csv), restricted to task="wsup", f=1, sw in {0.0, 0.1} -- the
only (sw, f) pair the inductive fold-0 chain actually trained (see
jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh /
sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh's own headers).

Read-only: never writes anywhere except the single --out markdown file (and
its own stdout log, written by the sbatch wrapper around it). No embeddings,
checkpoints, or CSVs are touched or regenerated -- every number here already
exists in long.csv/means.csv/selection_*.json on disk.

A (classifier, sw, input) cell -- or a selection group, or the LI-BYOL
selection itself -- present on only one side is NEVER silently dropped from
the main tables (shown as "n/a" there) and is additionally collected into
the final "Cells present on only one side" section so it can't be missed.

Usage:
    python scripts/compare_inductive_fold0.py \\
        --transductive-root outputs \\
        --inductive-root outputs/inductive \\
        --out outputs/logs/inductive/06_comparison.md
"""
import argparse
import csv
import json
import sys
from pathlib import Path

TASK = "wsup"
F_LABEL = 1.0
FOLD = "0"
SW_VALUES = ["0.0", "0.1"]
MODELS = ["linear", "mlp256", "mlp512x256", "knn", "rf"]
INPUTS = ["encoder", "projection"]

# group -> which grid tree (under <root>/grid_classifiers/<tree>/<config>/
# fold_0/config.json) its selected_config's hyperparameters live under.
GROUPS = [
    ("Linear_encoder", "heads"), ("Linear_projection", "heads"),
    ("MLP1_encoder", "heads"), ("MLP1_projection", "heads"),
    ("MLP2_encoder", "heads"), ("MLP2_projection", "heads"),
    ("KNN_encoder", "knn_rf"), ("KNN_projection", "knn_rf"),
    ("RF_encoder", "knn_rf"), ("RF_projection", "knn_rf"),
]


def _sw_key(value):
    """Canonicalise a CSV sw string ("0.0", "0", "0.00") to one of SW_VALUES,
    or None if it isn't one of the two we care about."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    for sw in SW_VALUES:
        if abs(f - float(sw)) < 1e-9:
            return sw
    return None


def load_long_csv(path):
    """Returns {(model, sw, input): row-dict} for task=wsup, f=1, fold=0,
    sw in SW_VALUES -- row-dict has test_macro_f1/test_pr_auc as float and
    f1_per_class_recomputed/class_names parsed from their JSON-list text."""
    if not path.is_file():
        return {}
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("task") != TASK or row.get("fold") != FOLD:
                continue
            try:
                if abs(float(row["f"]) - F_LABEL) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            sw = _sw_key(row.get("sw"))
            if sw is None:
                continue
            model = row.get("model")
            input_ = row.get("input")
            if model not in MODELS or input_ not in INPUTS:
                continue
            parsed = dict(row)
            parsed["test_macro_f1"] = float(row["test_macro_f1"])
            parsed["test_pr_auc"] = float(row["test_pr_auc"])
            parsed["f1_per_class_recomputed"] = json.loads(row["f1_per_class_recomputed"])
            parsed["class_names"] = json.loads(row["class_names"])
            out[(model, sw, input_)] = parsed
    return out


def load_means_csv(path):
    """Returns {(model, sw, input): test_macro_f1_std} for task=wsup, f=1,
    sw in SW_VALUES (transductive only -- inductive has n_folds=1, std is
    always NaN there and is intentionally never read)."""
    if not path.is_file():
        return {}
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("task") != TASK:
                continue
            try:
                if abs(float(row["f"]) - F_LABEL) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            sw = _sw_key(row.get("sw"))
            if sw is None:
                continue
            model = row.get("model")
            input_ = row.get("input")
            if model not in MODELS or input_ not in INPUTS:
                continue
            try:
                out[(model, sw, input_)] = float(row["test_macro_f1_std"])
            except (TypeError, ValueError):
                out[(model, sw, input_)] = float("nan")
    return out


def load_json(path):
    if not path.is_file():
        return None
    with open(path) as fh:
        return json.load(fh)


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    try:
        if x != x:  # NaN
            return "n/a"
    except TypeError:
        return "n/a"
    return f"{x:.{nd}f}"


def fmt_delta(a, b, nd=4):
    if a is None or b is None:
        return "n/a"
    return f"{a - b:+.{nd}f}"


def render_main_table(trans, ind, means_trans, input_, missing):
    """Main table for one input ('encoder'/'projection'): per classifier x
    sw, transductive/inductive/delta for test_macro_f1 (+ transductive std
    across the 5 folds, right next to its delta) and test_pr_auc."""
    lines = [
        f"### Main table -- {input_} input",
        "",
        "| classifier | sw | trans macro_f1 | ind macro_f1 | Δ macro_f1 | trans std (5-fold) | trans pr_auc | ind pr_auc | Δ pr_auc |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        for sw in SW_VALUES:
            key = (model, sw, input_)
            t = trans.get(key)
            i = ind.get(key)
            if t is None or i is None:
                missing.append(("main_table", model, sw, input_,
                                "transductive" if i is not None else
                                "inductive" if t is not None else "both"))
            tf1 = t["test_macro_f1"] if t else None
            if_ = i["test_macro_f1"] if i else None
            tpr = t["test_pr_auc"] if t else None
            ipr = i["test_pr_auc"] if i else None
            std = means_trans.get(key)
            lines.append(
                f"| {model} | {sw} | {fmt(tf1)} | {fmt(if_)} | {fmt_delta(tf1, if_)} "
                f"| {fmt(std)} | {fmt(tpr)} | {fmt(ipr)} | {fmt_delta(tpr, ipr)} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_per_class_table(trans, ind, input_, missing):
    """One small table per class name (encoder input only, per the request
    -- 'same layout' as the main table, with the aggregate metric swapped
    for that class's F1)."""
    # class order/names: prefer whichever side has data for a given cell;
    # fall back across cells so a single missing cell doesn't lose the
    # class list entirely.
    class_names = None
    for key in ((m, sw, input_) for m in MODELS for sw in SW_VALUES):
        row = trans.get(key) or ind.get(key)
        if row is not None:
            class_names = row["class_names"]
            break
    if class_names is None:
        return f"### Per-class F1 -- {input_} input\n\nNo data available (no cell present on either side).\n"

    lines = [f"### Per-class F1 -- {input_} input", ""]
    for class_idx, class_name in enumerate(class_names):
        lines.append(f"#### {class_name}")
        lines.append("")
        lines.append("| classifier | sw | trans F1 | ind F1 | Δ F1 |")
        lines.append("|---|---|---|---|---|")
        for model in MODELS:
            for sw in SW_VALUES:
                key = (model, sw, input_)
                t = trans.get(key)
                i = ind.get(key)
                tf1 = t["f1_per_class_recomputed"][class_idx] if t and class_idx < len(t["f1_per_class_recomputed"]) else None
                if_ = i["f1_per_class_recomputed"][class_idx] if i and class_idx < len(i["f1_per_class_recomputed"]) else None
                lines.append(f"| {model} | {sw} | {fmt(tf1)} | {fmt(if_)} | {fmt_delta(tf1, if_)} |")
        lines.append("")
    return "\n".join(lines)


def render_byol_selection(trans_root, ind_root, missing):
    trans_sel = load_json(trans_root / "grid_byol" / "selection" / f"selection_v1_fold{FOLD}.json")
    ind_sel = load_json(ind_root / "grid_byol" / "selection" / f"selection_v1_fold{FOLD}.json")
    if trans_sel is None or ind_sel is None:
        missing.append(("byol_selection", "-", "-", "-",
                         "transductive" if ind_sel is not None else
                         "inductive" if trans_sel is not None else "both"))

    def _fmt_sel(sel):
        if sel is None:
            return "n/a", "n/a", "n/a"
        tied = ", ".join(sel.get("tied_configs", []))
        return sel.get("selected_config", "n/a"), fmt(sel.get("best_f1")), tied or "(none)"

    t_sel, t_f1, t_tied = _fmt_sel(trans_sel)
    i_sel, i_f1, i_tied = _fmt_sel(ind_sel)

    lines = [
        "### LI-BYOL config selection (selection_v1_fold0.json)",
        "",
        "| | transductive | inductive |",
        "|---|---|---|",
        f"| selected_config | {t_sel} | {i_sel} |",
        f"| best_f1 | {t_f1} | {i_f1} |",
        f"| tied_configs | {t_tied} | {i_tied} |",
        "",
    ]
    return "\n".join(lines)


HEAD_KEYS = ["input", "hidden", "aug", "lr", "wd", "batch_size", "scheduler"]
KNN_KEYS = ["input", "classifier", "knn_k", "knn_weights"]
RF_KEYS = ["input", "classifier", "rf_n_estimators", "rf_max_depth", "rf_min_samples_leaf"]


def _relevant_keys(config):
    if config is None:
        return HEAD_KEYS
    if "knn_k" in config:
        return KNN_KEYS
    if "rf_n_estimators" in config:
        return RF_KEYS
    return HEAD_KEYS


def render_group_selection(trans_root, ind_root, missing):
    lines = [
        "### Classifier-grid selection, 10 groups (selection_<group>_fold0.json)",
        "",
    ]
    for group, tree in GROUPS:
        trans_sel = load_json(trans_root / "grid_classifiers" / "selection" / f"selection_{group}_fold{FOLD}.json")
        ind_sel = load_json(ind_root / "grid_classifiers" / "selection" / f"selection_{group}_fold{FOLD}.json")
        if trans_sel is None or ind_sel is None:
            missing.append(("group_selection", group, "-", "-",
                             "transductive" if ind_sel is not None else
                             "inductive" if trans_sel is not None else "both"))

        trans_name = trans_sel.get("selected_config") if trans_sel else None
        ind_name = ind_sel.get("selected_config") if ind_sel else None

        trans_cfg = load_json(trans_root / "grid_classifiers" / tree / str(trans_name) / f"fold_{FOLD}" / "config.json") if trans_name else None
        ind_cfg = load_json(ind_root / "grid_classifiers" / tree / str(ind_name) / f"fold_{FOLD}" / "config.json") if ind_name else None
        if trans_name is not None and trans_cfg is None:
            missing.append(("group_config", group, trans_name, "-", "inductive_or_config_missing_transductive"))
        if ind_name is not None and ind_cfg is None:
            missing.append(("group_config", group, ind_name, "-", "inductive_config_missing"))

        keys = _relevant_keys(trans_cfg or ind_cfg)
        differs = trans_name != ind_name or any(
            (trans_cfg or {}).get(k) != (ind_cfg or {}).get(k) for k in keys
        )

        lines.append(f"**{group}**{'  _(differs)_' if differs else ''}")
        lines.append("")
        lines.append("| | transductive | inductive |")
        lines.append("|---|---|---|")
        lines.append(f"| selected_config | {trans_name or 'n/a'} | {ind_name or 'n/a'} |")
        lines.append(f"| best_f1 | {fmt((trans_sel or {}).get('best_f1'))} | {fmt((ind_sel or {}).get('best_f1'))} |")
        for k in keys:
            tv = (trans_cfg or {}).get(k, "n/a")
            iv = (ind_cfg or {}).get(k, "n/a")
            lines.append(f"| {k} | {tv} | {iv} |")
        lines.append("")
    return "\n".join(lines)


def render_missing(missing):
    lines = ["### Cells present on only one side", ""]
    if not missing:
        lines.append("None -- every cell checked above exists on both sides.")
        lines.append("")
        return "\n".join(lines)
    lines.append("| kind | key1 | key2 | key3 | missing_from |")
    lines.append("|---|---|---|---|---|")
    for kind, k1, k2, k3, missing_from in missing:
        lines.append(f"| {kind} | {k1} | {k2} | {k3} | {missing_from} |")
    lines.append("")
    return "\n".join(lines)


def build_report(trans_summary_dir, ind_summary_dir, trans_root, ind_root):
    trans_long = load_long_csv(trans_summary_dir / "long.csv")
    ind_long = load_long_csv(ind_summary_dir / "long.csv")
    means_trans = load_means_csv(trans_summary_dir / "means.csv")

    missing = []

    parts = [
        "# Inductive fold-0 vs transductive comparison",
        "",
        f"task={TASK}, f={F_LABEL}, fold={FOLD}, sw in {SW_VALUES}. "
        "Δ = transductive − inductive. Per-class F1 breakdown is encoder-input only "
        "(per the request); the noise-reference transductive std (macro F1 across the "
        "transductive pipeline's 5 folds, from means.csv) is folded into each main "
        "table's own column, directly next to its Δ, rather than a separate table.",
        "",
        "## 1-4. Main tables (macro F1 + PR AUC, with transductive 5-fold std) and per-class F1",
        "",
        render_main_table(trans_long, ind_long, means_trans, "encoder", missing),
        render_per_class_table(trans_long, ind_long, "encoder", missing),
        render_main_table(trans_long, ind_long, means_trans, "projection", missing),
        "## 5. Selection comparison, fold 0",
        "",
        render_byol_selection(trans_root, ind_root, missing),
        render_group_selection(trans_root, ind_root, missing),
        "## 6. Missing cells",
        "",
        render_missing(missing),
    ]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transductive-root", type=Path, default=Path("outputs"),
                     help="root containing final_classifiers/summary/{long,means}.csv, "
                          "grid_byol/selection/, grid_classifiers/{selection,heads,knn_rf}/")
    ap.add_argument("--inductive-root", type=Path, default=Path("outputs/inductive"),
                     help="same layout as --transductive-root, under the inductive tree")
    ap.add_argument("--out", type=Path, default=Path("outputs/logs/inductive/06_comparison.md"))
    args = ap.parse_args()

    trans_summary_dir = args.transductive_root / "final_classifiers" / "summary"
    ind_summary_dir = args.inductive_root / "final_classifiers" / "summary"

    if not (trans_summary_dir / "long.csv").is_file():
        sys.exit(f"ERROR: {trans_summary_dir / 'long.csv'} not found")
    if not (ind_summary_dir / "long.csv").is_file():
        sys.exit(f"ERROR: {ind_summary_dir / 'long.csv'} not found")

    report = build_report(trans_summary_dir, ind_summary_dir, args.transductive_root, args.inductive_root)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(report)
    print(f"Wrote {args.out} ({len(report)} bytes)")


if __name__ == "__main__":
    main()
