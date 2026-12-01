"""
make_val_split_cv.py — carve a stratified 20% validation split out of an
existing labelled_train_idx_f{f}.npy (one BYOL cross-val fold, one label
fraction), WITHOUT dropping non-pure sources.

Differs from make_val_split.py in two ways (make_val_split.py itself is left
unchanged — it still operates on the full train_idx.npy, pure sources only):

  1. Source file: labelled_train_idx_f{f}.npy, not train_idx.npy. This is the
     label-fraction-restricted training set (what the downstream classifier
     actually trains on for a given f), not the full BYOL train split. f=1
     maps to "labelled_train_idx_f1.npy" (same int-vs-float string formatting
     used throughout this project, e.g. extract_cv_projections.py's f_str).

  2. ALL sources are kept, not just "initial_pure" ones. Stratification is on
     6 groups: the 5 initial_pure classes (for sources that have exactly one
     of the first 5 labels set) plus one extra "non-pure" bucket for every
     other source. Nothing is dropped — "non-pure" sources still end up in
     either train_sub or val, they just aren't individually class-balanced
     the way the 5 pure classes are.

A group (any of the 6) with fewer than 2 members can't be given to
sklearn's stratify= (train_test_split raises on single-member classes), so
such a group is assigned ENTIRELY to train_sub and a warning is printed
listing it — val never ends up with a group it can't have at least 1 member
of while train_sub also keeps at least 1 (the whole point of the >=2 check).

Usage:
    python scripts/make_val_split_cv.py \\
        --split-dir outputs/data_splits/2/cross_val_0 --data-seed 2 --f 0.1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import apply_label_set, class_names_for

LABEL_SET = "initial_pure"
NON_PURE_GROUP = "non-pure"
VAL_FRACTION = 0.20
MIN_GROUP_SIZE = 2  # below this, a group can't be stratify-split at all
DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")
F_CHOICES = [0.05, 0.1, 0.25, 0.5, 1]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True, type=Path,
                    help="Folder containing labelled_train_idx_f{f}.npy "
                         "(e.g. a data_splits/<seed>/cross_val_<i>/ dir).")
    ap.add_argument("--data-seed", required=True, type=int,
                    help="random_state for the stratified split.")
    ap.add_argument("--f", required=True, type=float, choices=F_CHOICES,
                    help="Label fraction (selects which labelled_train_idx_f{f}.npy to split).")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Directory containing labels_filtered.npy.")
    ap.add_argument("--overwrite", action="store_true", default=False)
    return ap.parse_args()


def main():
    args = parse_args()

    # Same int-vs-float string formatting as extract_cv_projections.py's
    # f_str / train_byol.py's _f_str: f=1 -> "1", f=0.1 -> "0.1".
    f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)

    lab_idx_path = args.split_dir / f"labelled_train_idx_f{f_str}.npy"
    if not lab_idx_path.exists():
        sys.exit(f"ERROR: {lab_idx_path} not found.")

    train_sub_path = args.split_dir / f"train_sub_idx_f{f_str}.npy"
    val_path       = args.split_dir / f"val_idx_f{f_str}.npy"
    if not args.overwrite:
        for p in (train_sub_path, val_path):
            if p.exists():
                sys.exit(f"ERROR: {p} already exists. Pass --overwrite to replace it.")

    lab_idx = np.load(lab_idx_path)
    print(f"Loaded labelled_train_idx_f{f_str}: {len(lab_idx)} sources from {lab_idx_path}")

    labels_path = args.data_dir / "labels_filtered.npy"
    if not labels_path.exists():
        sys.exit(f"ERROR: {labels_path} not found.")
    labels_full = np.load(labels_path)

    # ── build the 6-way stratification group for every source — nothing is
    #    dropped (unlike make_val_split.py, which drops non-pure sources). ──
    lab_labels_20 = labels_full[lab_idx]
    pure_sub, pure_mask = apply_label_set(lab_labels_20, LABEL_SET)
    class_names = class_names_for(LABEL_SET)

    groups = np.full(len(lab_idx), NON_PURE_GROUP, dtype=object)
    pure_class_ids = pure_sub.argmax(axis=1)
    groups[pure_mask] = np.array(class_names, dtype=object)[pure_class_ids]

    # ── groups too small to stratify-split go entirely to train_sub ────────
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    small_groups = unique_groups[group_counts < MIN_GROUP_SIZE]

    if small_groups.size:
        print(f"WARNING: {len(small_groups)} group(s) have fewer than "
              f"{MIN_GROUP_SIZE} member(s) and go entirely to train_sub "
              "(too few to stratify a split on):")
        for g in small_groups:
            n = int((groups == g).sum())
            print(f"  '{g}': {n} member(s)")

    small_mask = np.isin(groups, small_groups)
    stratifiable_mask = ~small_mask

    idx_small = lab_idx[small_mask]
    idx_strat = lab_idx[stratifiable_mask]
    groups_strat = groups[stratifiable_mask]

    train_sub_part, val_idx = train_test_split(
        idx_strat,
        test_size=VAL_FRACTION,
        random_state=args.data_seed,
        stratify=groups_strat,
    )
    # Small groups are never split — they're entirely train_sub, as specified.
    train_sub_idx = np.concatenate([idx_small, train_sub_part])

    np.save(train_sub_path, train_sub_idx)
    np.save(val_path, val_idx)
    print(f"Saved train_sub_idx_f{f_str}.npy ({len(train_sub_idx)} sources) -> {train_sub_path}")
    print(f"Saved val_idx_f{f_str}.npy       ({len(val_idx)} sources) -> {val_path}")

    # ── per-group counts for train_sub and val (dict lookup, not position —
    #    lab_idx is not necessarily sorted/contiguous) ──────────────────────
    idx_to_group = dict(zip(lab_idx.tolist(), groups.tolist()))

    def _counts(idx_arr):
        g = [idx_to_group[int(i)] for i in idx_arr]
        vals, cnts = np.unique(g, return_counts=True)
        return dict(zip(vals.tolist(), cnts.tolist()))

    print(f"\nGroup counts ({LABEL_SET} classes + '{NON_PURE_GROUP}'):")
    print(f"  train_sub: {_counts(train_sub_idx)}")
    print(f"  val:       {_counts(val_idx)}")


if __name__ == "__main__":
    main()
