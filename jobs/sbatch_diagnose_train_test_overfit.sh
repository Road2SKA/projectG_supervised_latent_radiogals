#!/bin/bash
#SBATCH --job-name=diagnose_train_test_overfit
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/overfit_diag_v2/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/overfit_diag_v2/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# v2 rerun (claude/handover-nested-cv.md stage 24): each (fold, sw, test)
# cell now gets its own order-independent rng via
# src/suplat/eval/retrieval.py's make_rng(), replacing the old single rng
# shared and advanced sequentially across the whole fold x sw x test loop
# (stage 23's finding -- that made every cell's numbers depend on
# execution order, except fold 0, which happened to go first). Also now
# saves per-point (not just aggregated) test-4 10th-same-class-neighbour
# distances to overfit_knn10_dist_per_point.parquet.
#
# The PREVIOUS (v1, sequential-rng) outputs were moved to
# outputs/dataset_analysis/train_test_overfit/v1_sequential_rng/ before
# this rerun, so this job's own outputs won't silently overwrite them
# without a record.
#
# Runs scripts/diagnose_train_test_overfit.py for all 5 folds x 6 sw values
# (f=1, byol_preciseBN projections) -- CPU only, no GPU/model loading, just
# numpy over small (<=5469-row) projection arrays, so a single non-array
# task is enough (largest N x N similarity matrix is ~5469^2 floats, a few
# hundred MB, trivial for 16G).
#
# Diagnoses whether the sw=10 train/test nDCG@10 gap (train 0.535 vs
# test 0.240) is label memorisation in the BYOL friend loss or a pool-size
# artefact -- see the script's own module docstring for the four tests.
#
# Run `mkdir -p outputs/logs/nested_v1/overfit_diag_v2` before submitting
# this job -- sbatch does not create missing --output/--error directories.
# (Already created directly, not via a job, per CLAUDE.md's logging rule.)
#
# DRY_RUN=1: print the command this job would run (and, via the script's
# own --dry-run passthrough, every resolved (fold, sw) backbone dir),
# without running python or touching disk.

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"

DRY_RUN="${DRY_RUN:-0}"

CMD=(python scripts/diagnose_train_test_overfit.py)
if [ "${DRY_RUN}" = "1" ]; then
    CMD+=(--dry-run)
fi

echo "=== diagnose_train_test_overfit — $(date) ==="
echo "[CMD] ${CMD[*]}"
"${CMD[@]}"
echo "=== Done — $(date) ==="
