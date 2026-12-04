#!/bin/bash
#SBATCH --job-name=summarise_probe_bn_diagnostic
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises jobs/sbatch_probe_bn_diagnostic.sh's 20 runs
# (outputs/diagnostics/probe_bn/<bn>/sw<sw>/cross_val_<i>/). Run this AFTER
# that array job has fully completed (not chained automatically).
#
# Prints:
#   1. Mean (+ std) test macro F1 per (bn, sw), averaged over the 5 folds --
#      macro F1 computed via argmax on test_probs.npy/test_labels.npy, same
#      convention as notebooks/classification.ipynb's cross-fold F1 cells
#      (test_labels.npy may be one-hot (ndim==2) or already class ids
#      (ndim==1); argmax only applied in the former case).
#   2. The paired sw=0.1 minus sw=0.0 test macro F1 difference per fold, for
#      each bn mode separately.

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_probe_bn_diagnostic — $(date) ==="

python - <<'PYEOF'
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path("outputs/diagnostics/probe_bn")
BN_VALUES = ["train", "eval"]
SW_VALUES = ["0.0", "0.1"]
N_FOLDS = 5


def macro_f1(fold_dir):
    probs = np.load(fold_dir / "test_probs.npy")
    labels = np.load(fold_dir / "test_labels.npy")
    y_true = labels.argmax(axis=1) if labels.ndim == 2 else labels
    y_pred = probs.argmax(axis=1)
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


f1_by_bn_sw_fold = {}  # {(bn, sw): {fold: f1}}
for bn in BN_VALUES:
    for sw in SW_VALUES:
        per_fold = {}
        for fold in range(N_FOLDS):
            fold_dir = ROOT / bn / f"sw{sw}" / f"cross_val_{fold}"
            if not (fold_dir / "test_probs.npy").exists():
                print(f"WARNING: missing {fold_dir}/test_probs.npy -- skipping")
                continue
            per_fold[fold] = macro_f1(fold_dir)
        f1_by_bn_sw_fold[(bn, sw)] = per_fold

print(f"\n{'=' * 60}\n1. Mean test macro F1 per (bn, sw)\n{'=' * 60}")
for bn in BN_VALUES:
    for sw in SW_VALUES:
        per_fold = f1_by_bn_sw_fold[(bn, sw)]
        n = len(per_fold)
        if n == 0:
            print(f"bn={bn:<5s} sw={sw}: no folds found")
            continue
        vals = np.array(list(per_fold.values()))
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
        if n != N_FOLDS:
            print(f"WARNING: bn={bn} sw={sw} has {n}/{N_FOLDS} folds")
        print(f"bn={bn:<5s} sw={sw}: f1_macro = {mean:.4f} +/- {std:.4f}  (n_folds={n})")

print(f"\n{'=' * 60}\n2. Paired sw=0.1 - sw=0.0 test macro F1 diff, per fold\n{'=' * 60}")
for bn in BN_VALUES:
    f1_sw0 = f1_by_bn_sw_fold[(bn, "0.0")]
    f1_sw01 = f1_by_bn_sw_fold[(bn, "0.1")]
    common_folds = sorted(set(f1_sw0) & set(f1_sw01))
    if len(common_folds) != N_FOLDS:
        print(f"WARNING: bn={bn} has {len(common_folds)}/{N_FOLDS} folds common to both sw values")
    print(f"bn={bn}:")
    diffs = []
    for fold in common_folds:
        diff = f1_sw01[fold] - f1_sw0[fold]
        diffs.append(diff)
        print(f"  fold {fold}: {diff:+.4f}  (sw0.1={f1_sw01[fold]:.4f}  sw0.0={f1_sw0[fold]:.4f})")
    if diffs:
        print(f"  mean diff: {np.mean(diffs):+.4f}")
PYEOF

echo "=== Done — $(date) ==="
