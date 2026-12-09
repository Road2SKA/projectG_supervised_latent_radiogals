"""
select_nested_seed2.py — model selection for the nested-CV seed-2 TUNING
grids, PER OUTER FOLD independently (unlike scripts/summarise_grid_seed1.py,
which selects once over a single train/val/test split).

Groups, one independent selection per (group, fold):
  Supervised                           jobs/sbatch_grid_supervised_nested_seed2.sh
                                        (outputs/grid_classifiers/supervised/,
                                        72 configs). Trains on raw images --
                                        no BYOL backbone dependency, so this
                                        group is scorable as soon as its own
                                        grid is complete.
  Linear/MLP1/MLP2 x {encoder, projection}
                                        jobs/sbatch_grid_heads_nested_seed2_v1.sh
                                        (outputs/grids_nested_seed2/heads_v1/,
                                        432 configs = 6 groups x 72). VICReg
                                        is fixed ON (claude/handover-nested-cv.md
                                        item 6), so this reads the v1-restricted
                                        heads grid, not the original
                                        grids_nested_seed2/heads/ -- heads_v1/
                                        lives as a sibling under the SAME
                                        grids_nested_seed2/ root (not a
                                        separate grids_nested_seed2_v1/ tree)
                                        because train_head.py's --out-dir
                                        allowed_roots guard only whitelists a
                                        fixed set of top-level trees.
  KNN/RF x {encoder, projection}       jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh
                                        (outputs/grids_nested_seed2/knn_rf_v1/,
                                        32 configs = 4 groups x 8). APPENDIX
                                        ONLY -- reuses the v2 KNN/RF grid axes
                                        (scripts/summarise_grid_seed1.py's
                                        expected_knn_names_v2()/
                                        expected_rf_names_v2()): KNN k in
                                        {5,10,20,50} x weights in
                                        {uniform,distance}; RF n_estimators in
                                        {200,500} x max_depth in {None,20} x
                                        min_samples_leaf in {1,5}. No aug/lr/
                                        wd/batch/scheduler axes (neither
                                        classifier uses them -- train_knn_rf.py
                                        writes PLACEHOLDER constants for those
                                        config.json fields, so this script's
                                        tie-break still runs unchanged but
                                        every candidate within a KNN/RF group
                                        ties on everything except macro F1
                                        itself -- same as
                                        summarise_grid_seed1.py's own KNN/RF
                                        groups).
Any group whose grid isn't complete yet for a fold (directory missing, or
config.json/val_metrics.json missing for any of that group's expected
configs) is SKIPPED CLEANLY for that fold -- printed, not an error -- so
this script is useful for Supervised today and the heads/KNN/RF groups
whenever their grid finishes, without editing anything.

Metric: each run's own val_metrics.json "val_macro_f1" field. Under
--split-mode tuning (which all three grids now use) this IS the "report"
macro F1 on val_idx_f1 -- a genuinely separate split from early-stopping --
see scripts/train_head.py / scripts/train_supervised.py / scripts/
train_knn_rf.py's --split-mode docstring (KNN/RF have no early-stopping
loop at all, so there is no separate monitor split for them either way --
they still train on train_tuning_idx_f1, the SAME training data the heads
grid uses, for a like-for-like comparison). NOT the same thing as
score_nested_seed2.py's BYOL-sweep selection metric (LogReg-on-encoder-
embedding F1); this is the downstream head/supervised/KNN/RF-training grid.

Selection rule: identical to scripts/summarise_grid_seed1.py's
select_for_group_v2() -- 0.01 tie tolerance (TIE_TOLERANCE), tie-break
(fewest trainable params, then aug=='off', then higher wd, then batch size
256, then scheduler 'none') -- this grid (unlike the original 18/108-config
one) sweeps batch size and scheduler too, so the v2 tie-break's two extra
levels apply here, per the task.

test_metrics.json / test_idx / test_index / test_encodings / test_projections
are NEVER read anywhere in this script -- model selection must never see
the held-out test fold. See tests/test_select_nested_seed2_no_test_access.py
(an AST check, not just a runtime check).

Outputs, under --out-dir (default outputs/grid_classifiers/selection/):
  selection_<group>_fold<i>.json   one per (group, fold) that was scorable:
                                    best_f1, tied_configs, selected_config,
                                    tie_break_rule, n_configs_available
  <group>_fold_table.csv           config x fold table of val_macro_f1,
                                    one per group
  table_<group>.tex                LaTeX longtable, bold=selected per fold,
                                    $^\\dagger$=tied per fold (same
                                    bold/dagger-per-cell convention as
                                    scripts/hyperparameter_sweep/
                                    make_latex_table_nested_seed2.py)

Usage:
    python scripts/select_nested_seed2.py
    python scripts/select_nested_seed2.py --groups Supervised --folds 0 1
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_head import build_head                                    # noqa: E402
from train_supervised import build_model as build_supervised_model   # noqa: E402

FOLDS = [0, 1, 2, 3, 4]
TIE_TOLERANCE = 0.01  # same rule/tolerance as summarise_grid_seed1.py's select_for_group()

BATCHES = ["64", "256"]
SCHEDULERS = ["none", "plateau"]
AUGS = ["off", "quart_ext_nonoise"]
LRS = ["3e-4", "1e-3", "3e-3"]
WDS = ["0", "1e-2", "1e-1"]

HIDDEN_TAGS = ["lin", "h256", "h512-256"]          # same order as jobs/sbatch_grid_heads_nested_seed2_v1.sh
HIDDEN_SIZES_FOR_TAG = {"lin": [], "h256": [256], "h512-256": [512, 256]}
INPUTS = ["encoder", "projection"]
GROUP_TAG_FOR = {"lin": "Linear", "h256": "MLP1", "h512-256": "MLP2"}

# KNN/RF grid axes (MUST stay in sync with jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh
# / scripts/summarise_grid_seed1.py's KNN_KS/KNN_WEIGHTS_V2/RF_N_ESTIMATORS_V2/
# RF_MAX_DEPTHS_V2/RF_MIN_SAMPLES_LEAFS_V2). No aug/lr/wd/batch/scheduler axes.
KNN_KS = ["5", "10", "20", "50"]
KNN_WEIGHTS = ["uniform", "distance"]
RF_N_ESTIMATORS = ["200", "500"]
RF_MAX_DEPTHS = ["none", "20"]
RF_MIN_SAMPLES_LEAFS = ["1", "5"]

# "Supervised", then every (hidden-tag, input) head group, Linear/MLP1/MLP2
# x encoder/projection, then KNN/RF x encoder/projection -- the order the
# task lists them in.
GROUP_ORDER = (
    ["Supervised"]
    + [f"{GROUP_TAG_FOR[htag]}_{inp}" for htag in HIDDEN_TAGS for inp in INPUTS]
    + [f"{clf}_{inp}" for clf in ("KNN", "RF") for inp in INPUTS]
)


def expected_names_supervised():
    """All 72 expected config-dir names, exactly as
    jobs/sbatch_grid_supervised_nested_seed2.sh constructs NAME."""
    return [
        f"{aug}_lr{lr}_wd{wd}_bs{batch}_sch{scheduler}"
        for aug in AUGS for lr in LRS for wd in WDS
        for batch in BATCHES for scheduler in SCHEDULERS
    ]


def expected_names_heads(htag, inp):
    """All 72 expected config-dir names for one (hidden-tag, input) group,
    exactly as jobs/sbatch_grid_heads_nested_seed2_v1.sh constructs NAME."""
    return [
        f"{htag}_{inp}_{aug}_lr{lr}_wd{wd}_bs{batch}_sch{scheduler}"
        for aug in AUGS for lr in LRS for wd in WDS
        for batch in BATCHES for scheduler in SCHEDULERS
    ]


def expected_names_knn(inp):
    """All 8 expected KNN config-dir names for one input, exactly as
    jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh constructs NAME (same naming
    as scripts/summarise_grid_seed1.py's expected_knn_names_v2())."""
    return [f"knn_{inp}_k{k}_w{weights}" for k in KNN_KS for weights in KNN_WEIGHTS]


def expected_names_rf(inp):
    """All 8 expected RF config-dir names for one input, exactly as
    jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh constructs NAME (same naming
    as scripts/summarise_grid_seed1.py's expected_rf_names_v2())."""
    return [
        f"rf_{inp}_n{n_est}_d{max_depth}_l{min_leaf}"
        for n_est in RF_N_ESTIMATORS for max_depth in RF_MAX_DEPTHS for min_leaf in RF_MIN_SAMPLES_LEAFS
    ]


def expected_names_for_group(group):
    if group == "Supervised":
        return expected_names_supervised()
    if group == "KNN_encoder":
        return expected_names_knn("encoder")
    if group == "KNN_projection":
        return expected_names_knn("projection")
    if group == "RF_encoder":
        return expected_names_rf("encoder")
    if group == "RF_projection":
        return expected_names_rf("projection")
    for htag in HIDDEN_TAGS:
        for inp in INPUTS:
            if group == f"{GROUP_TAG_FOR[htag]}_{inp}":
                return expected_names_heads(htag, inp)
    raise ValueError(f"unknown group {group!r}")


def grid_dir_for_group(group, supervised_grid_dir, heads_grid_dir, knn_rf_grid_dir):
    if group == "Supervised":
        return supervised_grid_dir
    if group.startswith("KNN_") or group.startswith("RF_"):
        return knn_rf_grid_dir
    return heads_grid_dir


# ── trainable-parameter counting (cached) ───────────────────────────────────
_head_param_cache = {}
_supervised_param_count = {}


def count_head_params(in_dim, hidden_sizes, n_classes):
    key = (in_dim, tuple(hidden_sizes), n_classes)
    if key not in _head_param_cache:
        model = build_head(in_dim, list(hidden_sizes), n_classes)
        _head_param_cache[key] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return _head_param_cache[key]


def count_supervised_params(n_classes):
    if n_classes not in _supervised_param_count:
        model = build_supervised_model(n_classes)  # CPU-only, no .to(device) call in build_model
        _supervised_param_count[n_classes] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return _supervised_param_count[n_classes]


def trainable_params_for(group, config):
    if group == "Supervised":
        return count_supervised_params(config["n_classes"])
    if group.startswith("KNN_") or group.startswith("RF_"):
        # Neither classifier has a PyTorch-style trainable-parameter count --
        # a deliberate CONSTANT (not a real count), same convention as
        # scripts/summarise_grid_seed1.py's build_row_v2(), so the "fewest
        # trainable params" tie-break level is always a no-op tie within a
        # KNN/RF group and falls through to the next level.
        return 0
    return count_head_params(config["in_dim"], config["hidden_sizes"], config["n_classes"])


# ── scan one group's grid directory for one fold ────────────────────────────
def scan_group_fold(grid_dir, expected_names, fold):
    """Returns (rows, missing): rows is a list of (name, config, val_macro_f1,
    trainable_params placeholder None -- filled in by caller) for complete
    configs; missing is the expected names with no complete
    config.json+val_metrics.json for this fold. Only ever opens config.json
    and val_metrics.json -- never test_metrics.json or any test_* file."""
    rows, missing = [], []
    for name in expected_names:
        fold_dir = grid_dir / name / f"fold_{fold}"
        cfg_path, met_path = fold_dir / "config.json", fold_dir / "val_metrics.json"
        if not cfg_path.exists() or not met_path.exists():
            missing.append(name)
            continue
        with open(cfg_path) as fh:
            config = json.load(fh)
        with open(met_path) as fh:
            metrics = json.load(fh)
        rows.append((name, config, metrics["val_macro_f1"]))
    return rows, missing


# ── selection (identical rule to summarise_grid_seed1.py's select_for_group_v2) ─
def tie_break_key(trainable_params, aug, wd, batch, scheduler):
    aug_rank = 0 if aug == "off" else 1               # prefer aug == "off"
    batch_rank = 0 if int(batch) == 256 else 1        # prefer batch size 256
    scheduler_rank = 0 if scheduler == "none" else 1  # prefer no LR scheduler
    return (trainable_params, aug_rank, -float(wd), batch_rank, scheduler_rank)  # prefer higher wd


TIE_BREAK_RULE_DESC = (
    "fewest trainable params, then aug=='off', then higher weight decay, "
    "then batch size 256, then scheduler 'none' "
    "(same as scripts/summarise_grid_seed1.py's select_for_group_v2)"
)


def select(rows, trainable_params_by_name):
    """rows: list of (name, config, val_macro_f1). Returns (best_f1,
    tied_names, selected_name)."""
    best_f1 = max(f1 for _, _, f1 in rows)
    tied = [(name, config) for name, config, f1 in rows if best_f1 - f1 <= TIE_TOLERANCE]
    selected_name = min(
        tied,
        key=lambda nc: tie_break_key(
            trainable_params_by_name[nc[0]], nc[1]["aug"], nc[1]["wd"],
            nc[1]["batch_size"], nc[1]["scheduler"],
        ),
    )[0]
    return best_f1, sorted(name for name, _ in tied), selected_name


# ── LaTeX table (bold=selected, dagger=tied, per cell, per fold) ───────────
def fmt_run_name(name):
    return name.replace("_", r"\_")


def write_group_table(tex_path, group, table_rows, folds, selections):
    """table_rows: run_name -> {fold: val_macro_f1}. selections: fold ->
    {"selected": name, "tied": set(names)} or None (fold skipped)."""
    ncols = 1 + len(folds) + 1
    colspec = "l" + "r" * (len(folds) + 1)
    header = "Config & " + " & ".join(f"Fold {f}" for f in folds) + r" & Mean \\"
    caption = (
        rf"\caption{{Nested-CV seed-2 TUNING grid, {group} -- val\_macro\_F$_1$ "
        r"(report split, val\_idx\_f1) per configuration and outer fold, plus "
        r"the mean across folds. Per fold, the selected configuration is in "
        r"bold; $^\dagger$ marks every configuration within 0.01 of that "
        r"fold's best (the selected one included). Rows sorted by mean "
        r"F$_1$ descending.}"
        f"\n\\label{{tab:nested_seed2_{group.lower()}}}"
    )

    lines = [
        r"\begin{longtab}",
        rf"\begin{{longtable}}{{{colspec}}}",
        caption + r"\\",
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

    built = {}
    for run_name, f1_by_fold in table_rows.items():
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
            if sel and run_name == sel["selected"]:
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        built[run_name] = (cells, mean)

    ordered = sorted(built.items(), key=lambda kv: (kv[1][1] is None, -(kv[1][1] or 0)))
    for run_name, (cells, mean) in ordered:
        mean_str = f"{mean:.4f}" if mean is not None else "--"
        lines.append(f"    {fmt_run_name(run_name)} & " + " & ".join(cells) + f" & {mean_str} \\\\")

    lines.append(r"\end{longtable}")
    lines.append(r"\end{longtab}")
    tex_path.write_text("\n".join(lines) + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supervised-grid-dir", type=Path,
                     default=Path("outputs/grid_classifiers/supervised"))
    ap.add_argument("--heads-grid-dir", type=Path,
                     default=Path("outputs/grid_classifiers/heads"),
                     help="precise-BN heads grid (jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh); "
                          "the pre-pbn grids_nested_seed2/heads_v1 this used to default to is "
                          "archived (outputs/_archive/grid_classifiers_pre_pbn/heads_v1.tar)")
    ap.add_argument("--knn-rf-grid-dir", type=Path,
                     default=Path("outputs/grid_classifiers/knn_rf"),
                     help="precise-BN appendix KNN/RF grid (jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh); "
                          "the pre-pbn grids_nested_seed2/knn_rf_v1 this used to default to is "
                          "archived (outputs/_archive/grid_classifiers_pre_pbn/knn_rf_v1.tar)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/grid_classifiers/selection"))
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    ap.add_argument("--groups", nargs="+", default=GROUP_ORDER, choices=GROUP_ORDER)
    return ap.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for group in args.groups:
        grid_dir = grid_dir_for_group(group, args.supervised_grid_dir, args.heads_grid_dir, args.knn_rf_grid_dir)
        expected_names = expected_names_for_group(group)

        table_rows = {name: {} for name in expected_names}
        selections = {}
        any_fold_scored = False

        for fold in args.folds:
            if not grid_dir.is_dir():
                print(f"[SKIP] {group} fold {fold}: {grid_dir} does not exist yet")
                continue

            rows, missing = scan_group_fold(grid_dir, expected_names, fold)
            if missing:
                print(f"[SKIP] {group} fold {fold}: {len(missing)}/{len(expected_names)} "
                      f"configs incomplete (e.g. {missing[0]})")
                continue

            for name, config, f1 in rows:
                table_rows[name][fold] = f1

            trainable_params_by_name = {
                name: trainable_params_for(group, config) for name, config, _ in rows
            }
            best_f1, tied_names, selected_name = select(rows, trainable_params_by_name)
            selections[fold] = {"selected": selected_name, "tied": set(tied_names)}
            any_fold_scored = True

            sel_path = args.out_dir / f"selection_{group}_fold{fold}.json"
            with open(sel_path, "w") as fh:
                json.dump({
                    "group": group,
                    "fold": fold,
                    "metric": "val_macro_f1_report",
                    "n_configs_available": len(rows),
                    "n_configs_expected": len(expected_names),
                    "best_f1": best_f1,
                    "tie_tolerance": TIE_TOLERANCE,
                    "tied_configs": sorted(tied_names),
                    "selected_config": selected_name,
                    "tie_break_rule": TIE_BREAK_RULE_DESC,
                }, fh, indent=2)
            print(f"Wrote {sel_path}  (best={best_f1:.4f}  tied={len(tied_names)}  "
                  f"selected={selected_name})")

        if not any_fold_scored:
            print(f"[SKIP] {group}: no fold was scorable yet, no table written")
            continue

        table_csv_path = args.out_dir / f"{group}_fold_table.csv"
        with open(table_csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["run_name"] + [f"fold_{f}" for f in args.folds])
            for name in sorted(table_rows):
                writer.writerow([name] + [table_rows[name].get(f, "") for f in args.folds])
        print(f"Wrote {table_csv_path}")

        tex_path = args.out_dir / f"table_{group}.tex"
        write_group_table(tex_path, group, table_rows, args.folds, selections)
        print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
