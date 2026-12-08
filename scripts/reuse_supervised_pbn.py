"""
reuse_supervised_pbn.py — copies the existing Supervised production results
(outputs/production_nested_seed2/<task>/Supervised/, 35 = 7 cells x 5 folds)
into the new precise-BN production tree (outputs/production_nested_seed2_pbn/)
WITHOUT rerunning anything. Supervised (scripts/train_supervised.py) trains
on raw images, never on BYOL embeddings, so precise-BN recalibration of the
backbones cannot change its results -- see jobs/sbatch_prod_supervised_nested_seed2_v1.sh's
TASKS/FS/LABEL_SETS (fractions f in {0.05,0.1,0.25,0.5,1}, fri_vs_frii f=1,
multilabel f=1 -- 7 cells, no separate "wsup" task dir, since
fractions/f1 already covers that case for Supervised).

A full copy (shutil.copytree), not a symlink: outputs/production_nested_seed2/
is slated to be archived later, which would break a symlink-based reuse --
a real copy keeps outputs/production_nested_seed2_pbn/ self-contained and
independent of that tree's lifetime. Refuses to touch an existing target
rather than silently overwriting it.

Usage:
    python scripts/reuse_supervised_pbn.py \\
        --old-prod-dir outputs/production_nested_seed2 \\
        --new-prod-dir outputs/production_nested_seed2_pbn \\
        [--dry-run]
"""
import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_TASKS = ["fractions", "fri_vs_frii", "multilabel"]


def plan_copies(old_prod_dir, new_prod_dir, tasks):
    """Returns a list of (old_sup_dir, new_sup_dir) pairs to copy, after
    validating every old_sup_dir exists and no new_sup_dir already exists."""
    plan = []
    for task in tasks:
        old_sup = old_prod_dir / task / "Supervised"
        new_sup = new_prod_dir / task / "Supervised"
        if not old_sup.is_dir():
            raise FileNotFoundError(f"{old_sup} does not exist -- nothing to reuse for task {task!r}")
        if new_sup.exists() or new_sup.is_symlink():
            raise FileExistsError(f"{new_sup} already exists -- refusing to overwrite")
        plan.append((old_sup, new_sup))
    return plan


def apply_copies(plan):
    created = []
    for old_sup, new_sup in plan:
        new_sup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(old_sup, new_sup)
        created.append(new_sup)
    return created


def count_results(sup_dirs):
    return sum(1 for d in sup_dirs for _ in d.glob("*/cross_val_*/test_metrics.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-prod-dir", type=Path, default=Path("outputs/production_nested_seed2"))
    ap.add_argument("--new-prod-dir", type=Path, default=Path("outputs/production_nested_seed2_pbn"))
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        plan = plan_copies(args.old_prod_dir, args.new_prod_dir, args.tasks)
    except (FileNotFoundError, FileExistsError) as e:
        sys.exit(f"ERROR: {e}")

    n_results = count_results(old_sup for old_sup, _ in plan)
    for old_sup, new_sup in plan:
        print(f"[{'DRY_RUN ' if args.dry_run else ''}COPY] {old_sup} -> {new_sup}")

    if args.dry_run:
        print(f"Would copy {len(plan)} task dir(s) covering {n_results} result(s) total.")
        return

    created = apply_copies(plan)
    print(f"Copied {len(created)} task dir(s) covering {n_results} result(s) total.")


if __name__ == "__main__":
    main()
