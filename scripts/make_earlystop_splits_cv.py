"""
make_earlystop_splits_cv.py — carve an early-stop split out of each seed-2
CV fold's train_sub_idx_f{f}.npy (tuning mode) and separately out of the
full labelled pool train_sub_idx_f{f}.npy u val_idx_f{f}.npy (final mode).

New split design (decided 2026-12-05):
  tuning (3-way, used while tuning hyperparameters): train / selection /
    early-stop. "selection" is the EXISTING val_idx_f{f}.npy (untouched,
    not re-split here). "early-stop" is new, carved out of
    train_sub_idx_f{f}.npy only.
  final (2-way, used for the final run of an already-chosen config):
    train / early-stop. Carved out of train_sub_idx_f{f}.npy u
    val_idx_f{f}.npy (i.e. every labelled source for that fold/f) — once
    hyperparameters are chosen there is no separate selection split left to
    hold out.

EARLY_STOP_FRACTION=0.10 for BOTH modes, applied to each mode's own
"training part" base (train_sub for tuning, the full labelled pool for
final) — so final's early-stop set is larger in absolute count than
tuning's at the same fraction, since its base is bigger.

Same stratification method as make_val_split_cv.py (make_val_split_cv.py
itself is left completely unchanged): 6 groups — the 5 initial_pure classes
(for sources with exactly one of the first 5 labels set) plus one
"non-pure" bucket for every other source — MIN_GROUP_SIZE=2 (a group
smaller than this can't be given to sklearn's stratify= at all and goes
entirely to the "train" side of that split, with a warning), and
random_state=data_seed.

This script NEVER reads-then-rewrites or overwrites train_sub_idx_f{f}.npy,
val_idx_f{f}.npy, labelled_train_idx_f{f}.npy, test_idx.npy, or any other
existing split file — it only ever creates the 4 new per-(fold, f) files
below, and (like make_val_split_cv.py) refuses to overwrite ITS OWN output
without --overwrite.

Output per (fold, f):
  <split-root>/cross_val_<i>/train_tuning_idx_f{f}.npy
  <split-root>/cross_val_<i>/earlystop_tuning_idx_f{f}.npy
  <split-root>/cross_val_<i>/train_final_idx_f{f}.npy
  <split-root>/cross_val_<i>/earlystop_final_idx_f{f}.npy

Usage:
    python scripts/make_earlystop_splits_cv.py \\
        --split-root outputs/data_splits/2 --data-seed 2
    (defaults to all 5 folds x all 5 f values: 0.05, 0.1, 0.25, 0.5, 1)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import apply_label_set, class_names_for  # noqa: E402

LABEL_SET = "initial_pure"
NON_PURE_GROUP = "non-pure"
EARLY_STOP_FRACTION = 0.10
MIN_GROUP_SIZE = 2  # below this, a group can't be stratify-split at all
DEFAULT_DATA_DIR = Path("data/preprocessed/lotss")
F_CHOICES = [0.05, 0.1, 0.25, 0.5, 1]
FOLD_CHOICES = [0, 1, 2, 3, 4]


def f_str(f):
    """Same int-vs-float string formatting used throughout this project."""
    return str(int(f)) if f == int(f) else str(f)


def stratify_groups(idx, labels_full, class_names):
    """6-way group label (one of the 5 initial_pure classes, or
    "non-pure") for each dataset index in `idx`."""
    labels_20 = labels_full[idx]
    pure_sub, pure_mask = apply_label_set(labels_20, LABEL_SET)
    groups = np.full(len(idx), NON_PURE_GROUP, dtype=object)
    groups[pure_mask] = np.array(class_names, dtype=object)[pure_sub.argmax(axis=1)]
    return groups


def carve_early_stop(idx, labels_full, class_names, fraction, random_state, label=""):
    """Split `idx` (global dataset indices) into (train_idx, earlystop_idx),
    stratified on the 6-way group, same method as make_val_split_cv.py."""
    groups = stratify_groups(idx, labels_full, class_names)
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    small_groups = unique_groups[group_counts < MIN_GROUP_SIZE]

    if small_groups.size:
        print(f"  WARNING [{label}]: {len(small_groups)} group(s) have fewer than "
              f"{MIN_GROUP_SIZE} member(s) and go entirely to train "
              "(too few to stratify a split on):")
        for g in small_groups:
            n = int((groups == g).sum())
            print(f"    '{g}': {n} member(s)")

    small_mask = np.isin(groups, small_groups)
    stratifiable_mask = ~small_mask

    idx_small = idx[small_mask]
    idx_strat = idx[stratifiable_mask]
    groups_strat = groups[stratifiable_mask]

    train_part, earlystop_idx = train_test_split(
        idx_strat, test_size=fraction, random_state=random_state, stratify=groups_strat,
    )
    train_idx = np.concatenate([idx_small, train_part])
    return train_idx, earlystop_idx


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-root", required=True, type=Path,
                     help="outputs/data_splits/<seed> (contains cross_val_<i>/ subdirs)")
    ap.add_argument("--data-seed", required=True, type=int,
                     help="random_state for the stratified splits (same value used throughout seed-2).")
    ap.add_argument("--folds", type=int, nargs="+", default=FOLD_CHOICES, choices=FOLD_CHOICES)
    ap.add_argument("--fracs", type=float, nargs="+", default=F_CHOICES, choices=F_CHOICES)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                     help="Directory containing labels_filtered.npy.")
    ap.add_argument("--overwrite", action="store_true", default=False)
    return ap.parse_args()


def main():
    args = parse_args()

    labels_path = args.data_dir / "labels_filtered.npy"
    if not labels_path.exists():
        sys.exit(f"ERROR: {labels_path} not found.")
    labels_full = np.load(labels_path)
    class_names = class_names_for(LABEL_SET)

    for fold in args.folds:
        fold_dir = args.split_root / f"cross_val_{fold}"
        for f in args.fracs:
            fstr = f_str(f)

            lab_path       = fold_dir / f"labelled_train_idx_f{fstr}.npy"
            train_sub_path = fold_dir / f"train_sub_idx_f{fstr}.npy"
            val_path       = fold_dir / f"val_idx_f{fstr}.npy"
            for p in (lab_path, train_sub_path, val_path):
                if not p.exists():
                    sys.exit(f"ERROR: required split file missing: {p}")

            out_paths = {
                "train_tuning":     fold_dir / f"train_tuning_idx_f{fstr}.npy",
                "earlystop_tuning": fold_dir / f"earlystop_tuning_idx_f{fstr}.npy",
                "train_final":      fold_dir / f"train_final_idx_f{fstr}.npy",
                "earlystop_final":  fold_dir / f"earlystop_final_idx_f{fstr}.npy",
            }
            if not args.overwrite:
                existing = [str(p) for p in out_paths.values() if p.exists()]
                if existing:
                    sys.exit(f"ERROR: already exist (pass --overwrite to replace): {existing}")

            train_sub_idx = np.load(train_sub_path)
            val_idx       = np.load(val_path)

            print(f"\nfold {fold} f={fstr}")

            train_tuning_idx, earlystop_tuning_idx = carve_early_stop(
                train_sub_idx, labels_full, class_names, EARLY_STOP_FRACTION,
                args.data_seed, label=f"fold{fold} f{fstr} tuning")

            pooled_idx = np.concatenate([train_sub_idx, val_idx])
            train_final_idx, earlystop_final_idx = carve_early_stop(
                pooled_idx, labels_full, class_names, EARLY_STOP_FRACTION,
                args.data_seed, label=f"fold{fold} f{fstr} final")

            np.save(out_paths["train_tuning"],     train_tuning_idx)
            np.save(out_paths["earlystop_tuning"], earlystop_tuning_idx)
            np.save(out_paths["train_final"],      train_final_idx)
            np.save(out_paths["earlystop_final"],  earlystop_final_idx)

            print(f"  tuning: train_sub={len(train_sub_idx)} -> "
                  f"train_tuning={len(train_tuning_idx)} earlystop_tuning={len(earlystop_tuning_idx)}")
            print(f"  final:  train_sub+val={len(pooled_idx)} -> "
                  f"train_final={len(train_final_idx)} earlystop_final={len(earlystop_final_idx)}")


if __name__ == "__main__":
    main()
