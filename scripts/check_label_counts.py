"""
check_label_counts.py — verify labels_filtered.npy's row counts and
per-class counts for initial_pure, fri_vs_frii and initial_multilabel
against the paper's Table 3. See suplat.data.label_sets.apply_label_set()
for exactly how each of these is derived from the raw (N, 20) label matrix.

CPU only — this just loads a (N, 20) int8 array and sums columns; no model,
no GPU.

Usage:
    python scripts/check_label_counts.py [--data-dir DIR]

Exits 0 if every number matches, 1 otherwise (so this can gate a job/CI step).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import apply_label_set, class_names_for

DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")

# All expected numbers below are the paper's Table 3 values, verbatim.
EXPECTED_ALL_SOURCES = 7596

EXPECTED = {
    "initial_pure": {
        "rows": 6695,
        "per_class": {
            "FRI": 1890, "FRII": 4214, "Hybrids": 255,
            "Spirals": 109, "Relaxed doubles": 227,
        },
    },
    "fri_vs_frii": {
        "rows": 6395,
        "per_class": {"FRI": 2057, "FRII": 4338},
    },
    "initial_multilabel": {
        "rows": 7354,
        # "per-class positives": for initial_multilabel, rows can be
        # multi-hot (unlike initial_pure/fri_vs_frii), so these are total
        # positive-label counts per class, not row counts — a row with both
        # FRI and Hybrids set contributes to both FRI's and Hybrids' totals.
        "per_class": {
            "FRI": 2403, "FRII": 4684, "Hybrids": 748,
            "Spirals": 144, "Relaxed doubles": 359,
        },
    },
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Dir containing labels_filtered.npy (default matches "
                         "make_val_split.py's default).")
    return ap.parse_args()


def check(label, actual, expected):
    """Print OK/MISMATCH for one number; return whether it matched.
    Always prints (never short-circuits) so every number is reported even if
    an earlier one in the same label set already mismatched."""
    ok = actual == expected
    print(f"  [{'OK' if ok else 'MISMATCH'}] {label}: actual={actual}  expected={expected}")
    return ok


def main():
    args = parse_args()
    labels = np.load(args.data_dir / "labels_filtered.npy")  # (N_total, 20) multi-hot

    all_ok = True

    print("All sources:")
    all_ok &= check("n_sources", len(labels), EXPECTED_ALL_SOURCES)

    for label_set, exp in EXPECTED.items():
        print(f"\n{label_set}:")
        labels_sub, row_mask = apply_label_set(labels, label_set)
        all_ok &= check("rows", int(row_mask.sum()), exp["rows"])

        # class_names_for() returns names in the same column order LABEL_SETS
        # defines for this label set, which lines up 1:1 with labels_sub's
        # columns — see apply_label_set()'s `labels_20[row_mask][:, cols]`.
        class_names = class_names_for(label_set)
        counts = labels_sub.sum(axis=0)
        for name, count in zip(class_names, counts):
            all_ok &= check(name, int(count), exp["per_class"][name])

    print(f"\n{'ALL OK' if all_ok else 'MISMATCHES FOUND'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
