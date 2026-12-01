"""Carve a stratified (initial_pure) 20% validation split out of an
existing train_idx.npy, without modifying train_idx.npy itself.

Usage:
    python scripts/make_val_split.py --split-dir outputs/data_splits/1 --data-seed 1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import apply_label_set, class_names_for

LABEL_SET = "initial_pure"
VAL_FRACTION = 0.20
DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True, type=Path,
                    help="Folder containing train_idx.npy.")
    ap.add_argument("--data-seed", required=True, type=int,
                    help="random_state for the stratified split.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Directory containing labels_filtered.npy.")
    ap.add_argument("--overwrite", action="store_true", default=False)
    return ap.parse_args()


def main():
    args = parse_args()

    train_idx_path = args.split_dir / "train_idx.npy"
    if not train_idx_path.exists():
        sys.exit(f"ERROR: {train_idx_path} not found.")

    val_idx_path       = args.split_dir / "val_idx.npy"
    train_sub_idx_path = args.split_dir / "train_sub_idx.npy"
    if not args.overwrite:
        for p in (val_idx_path, train_sub_idx_path):
            if p.exists():
                sys.exit(f"ERROR: {p} already exists. Pass --overwrite to replace it.")

    train_idx = np.load(train_idx_path)
    print(f"Loaded train_idx: {len(train_idx)} sources from {train_idx_path}")

    labels_path = args.data_dir / "labels_filtered.npy"
    if not labels_path.exists():
        sys.exit(f"ERROR: {labels_path} not found.")
    labels_full = np.load(labels_path)

    # Same apply_label_set(...) + argmax(axis=1) pattern as
    # run_downstream_mlp_es.py:284,298, fed with labels_filtered.npy[train_idx]
    # since train_idx indexes the whole dataset, not a pre-split label file.
    train_labels_20 = labels_full[train_idx]
    labels_sub, pure_mask = apply_label_set(train_labels_20, LABEL_SET)
    class_ids = labels_sub.argmax(axis=1)
    class_names = class_names_for(LABEL_SET)

    n_dropped = len(train_idx) - int(pure_mask.sum())
    if n_dropped:
        print(f"Dropping {n_dropped} non-'{LABEL_SET}' sources (no single class to stratify on).")

    pure_train_idx = train_idx[pure_mask]

    train_sub_idx, val_idx = train_test_split(
        pure_train_idx,
        test_size=VAL_FRACTION,
        random_state=args.data_seed,
        stratify=class_ids,
    )

    np.save(train_sub_idx_path, train_sub_idx)
    np.save(val_idx_path, val_idx)
    print(f"Saved train_sub_idx.npy ({len(train_sub_idx)} sources) -> {train_sub_idx_path}")
    print(f"Saved val_idx.npy       ({len(val_idx)} sources) -> {val_idx_path}")

    pos_in_pure = {idx: i for i, idx in enumerate(pure_train_idx)}

    def _counts(idx_arr):
        cls = np.array([class_ids[pos_in_pure[i]] for i in idx_arr])
        return dict(zip(class_names, np.bincount(cls, minlength=len(class_names)).tolist()))

    print(f"\nClass counts ({LABEL_SET}):")
    print(f"  train_sub: {_counts(train_sub_idx)}")
    print(f"  val:       {_counts(val_idx)}")


if __name__ == "__main__":
    main()
