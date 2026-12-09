"""
compare_pbn_selection.py — diffs the per-(group, fold) model selections made
before (outputs/grid_classifiers/, pre-pbn) and after (outputs/grid_classifiers/selection/)
precise-BN recalibration of the tuning-view backbones (see
scripts/select_nested_seed2.py, jobs/byol_hyperparameter_tuning/
sbatch_select_pbn_nested_seed2.sh). Pure JSON comparison -- reads
selection_<group>_fold<i>.json from each tree, never re-reads any
val_metrics.json or re-fits anything.

A (group, fold) with a selection file on only one side is reported as
"OLD_ONLY"/"NEW_ONLY" (the other side's grid isn't complete/scored yet for
that cell) rather than silently skipped, since that's a materially different
situation from "ran both, same answer".

Already run for real (2026-12-08, see claude/handover-nested-cv.md stage
15: 41/50 selections changed) -- the --old-dir side's data (the flat,
pre-pbn selection_<group>_fold<i>.json files once directly under
grids_nested_seed2/) was archived into
outputs/_archive/grid_classifiers_pre_pbn/non_pbn_selection_tables.tar
shortly after, so this comparison cannot be meaningfully re-run against
the live tree any more -- --old-dir's default below is kept pointing at
the canonical (now-empty-of-those-files) top-level name for consistency,
not because re-running this is expected to work.

Usage:
    python scripts/compare_pbn_selection.py \\
        --old-dir outputs/grid_classifiers \\
        --new-dir outputs/grid_classifiers/selection \\
        --out-csv outputs/logs/nested_v1/select_pbn/pbn_selection_diff.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

DEFAULT_GROUPS = [
    "Linear_encoder", "Linear_projection",
    "MLP1_encoder", "MLP1_projection",
    "MLP2_encoder", "MLP2_projection",
    "KNN_encoder", "KNN_projection",
    "RF_encoder", "RF_projection",
]
DEFAULT_FOLDS = [0, 1, 2, 3, 4]
FIELDNAMES = ["group", "fold", "status", "old_selected", "new_selected",
              "changed", "old_best_f1", "new_best_f1", "delta_f1"]


def _load_selection(grid_dir, group, fold):
    path = grid_dir / f"selection_{group}_fold{fold}.json"
    if not path.is_file():
        return None
    with open(path) as fh:
        return json.load(fh)


def compare(old_dir, new_dir, groups, folds):
    rows = []
    for group in groups:
        for fold in folds:
            old = _load_selection(old_dir, group, fold)
            new = _load_selection(new_dir, group, fold)
            if old is None and new is None:
                continue
            if old is None:
                rows.append({"group": group, "fold": fold, "status": "NEW_ONLY",
                             "old_selected": "", "new_selected": new["selected_config"],
                             "changed": "", "old_best_f1": "", "new_best_f1": new["best_f1"],
                             "delta_f1": ""})
                continue
            if new is None:
                rows.append({"group": group, "fold": fold, "status": "OLD_ONLY",
                             "old_selected": old["selected_config"], "new_selected": "",
                             "changed": "", "old_best_f1": old["best_f1"], "new_best_f1": "",
                             "delta_f1": ""})
                continue
            changed = old["selected_config"] != new["selected_config"]
            rows.append({
                "group": group, "fold": fold, "status": "BOTH",
                "old_selected": old["selected_config"], "new_selected": new["selected_config"],
                "changed": changed,
                "old_best_f1": old["best_f1"], "new_best_f1": new["best_f1"],
                "delta_f1": new["best_f1"] - old["best_f1"],
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-dir", type=Path, default=Path("outputs/grid_classifiers"))
    ap.add_argument("--new-dir", type=Path, default=Path("outputs/grid_classifiers/selection"))
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS)
    ap.add_argument("--folds", type=int, nargs="+", default=DEFAULT_FOLDS)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    rows = compare(args.old_dir, args.new_dir, args.groups, args.folds)
    if not rows:
        sys.exit(f"ERROR: no selection_<group>_fold<i>.json found under {args.old_dir} or {args.new_dir}")

    n_changed = sum(1 for r in rows if r["status"] == "BOTH" and r["changed"])
    n_both = sum(1 for r in rows if r["status"] == "BOTH")
    n_one_sided = sum(1 for r in rows if r["status"] != "BOTH")
    for r in rows:
        if r["status"] != "BOTH":
            print(f"[{r['status']}] {r['group']} fold {r['fold']}")
        elif r["changed"]:
            print(f"[CHANGED] {r['group']} fold {r['fold']}: "
                  f"{r['old_selected']} (F1={r['old_best_f1']:.4f}) -> "
                  f"{r['new_selected']} (F1={r['new_best_f1']:.4f}, "
                  f"delta={r['delta_f1']:+.4f})")
        else:
            print(f"[same]    {r['group']} fold {r['fold']}: {r['old_selected']} "
                  f"(delta F1={r['delta_f1']:+.4f})")
    print(f"\n{n_changed}/{n_both} selections changed, {n_one_sided} cell(s) only scored on one side.")

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
