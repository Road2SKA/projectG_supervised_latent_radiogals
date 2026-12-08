"""
compute_rankme_before_after.py — standardized RankMe (encoder + projection)
for one backbone's embeddings before (data/byol/) and after (data/byol_preciseBN/
or any other --byol-subdir-name) precise-BN recalibration, written as one
CSV row. Used by jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh,
one call per array task, each writing its OWN file (named by --key) to
avoid concurrent-write corruption across array tasks -- merge them
afterwards with scripts/merge_rankme_csv.py.

"Standardized RankMe": RankMe (Garrido et al. 2023 -- see
suplat.trainer.trainer.effective_rank) computed on the per-dimension
z-scored array, not the raw one -- see the 2026-12-07 collapse diagnosis
for why raw RankMe is dominated by a few huge-scale dimensions and
understates real structure (confirmed on the encoder arrays specifically).

Usage:
    python scripts/compute_rankme_before_after.py \\
        --key labelfix_fold1_sw0.5_f1 \\
        --before-dir <run_dir>/cross_val_1/data/byol \\
        --after-dir  <run_dir>/cross_val_1/data/byol_preciseBN \\
        --out-csv outputs/logs/nested_v1/preciseBN/rankme_rows/labelfix_fold1_sw0.5_f1.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.trainer.trainer import effective_rank

FIELDNAMES = ["key", "fold", "sw", "f",
              "proj_std_rank_before", "proj_std_rank_after",
              "enc_std_rank_before", "enc_std_rank_after"]


def standardized_rank(path):
    arr = np.load(path).astype(np.float32)
    std = arr.std(axis=0, keepdims=True)
    std[std < 1e-12] = 1.0
    z = (arr - arr.mean(axis=0, keepdims=True)) / std
    return effective_rank(torch.from_numpy(z))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--sw", required=True)
    ap.add_argument("--f", required=True)
    ap.add_argument("--before-dir", required=True, type=Path)
    ap.add_argument("--after-dir", required=True, type=Path)
    ap.add_argument("--out-csv", required=True, type=Path)
    args = ap.parse_args()

    row = {"key": args.key, "fold": args.fold, "sw": args.sw, "f": args.f}
    for label, feat_file in (("proj", "labelled_train_projections.npy"),
                              ("enc", "labelled_train_encodings.npy")):
        before_path = args.before_dir / feat_file
        after_path = args.after_dir / feat_file
        if not before_path.exists():
            sys.exit(f"ERROR: missing {before_path}")
        if not after_path.exists():
            sys.exit(f"ERROR: missing {after_path}")
        row[f"{label}_std_rank_before"] = standardized_rank(before_path)
        row[f"{label}_std_rank_after"] = standardized_rank(after_path)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerow(row)
    print(f"Wrote {args.out_csv}: {row}")


if __name__ == "__main__":
    main()
