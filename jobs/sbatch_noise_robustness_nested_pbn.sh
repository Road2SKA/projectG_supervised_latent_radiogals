#!/bin/bash
#SBATCH --job-name=noise_robustness_nested_pbn
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/noise_robustness_pbn/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/noise_robustness_pbn/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Runs scripts/noise_robustness_nested.py for one outer fold (one per array
# task). This is pure EVALUATION -- every model.pt/BYOL checkpoint it reads
# already exists (backfilled by scripts/backfill_checkpoints_nested.py); no
# training happens here, so there is no --minimal-outputs flag to pass (that
# flag only exists on scripts/train_head.py / scripts/train_knn_rf.py).
#
# Two experiments per fold, both already implemented in the script:
#   - image noise  (sw in {0.0, 0.1} only, heads + Supervised)
#   - feature noise (sw in {0.0, 0.05, 0.1, 0.5, 1.0, 10.0}, heads only)
# Heads: Linear probe, MLP1 (256), MLP2 (512,256) -- encoder input, task=wsup
# checkpoints. Supervised: fractions/Supervised/f1. All read from
# $PERSIST_DIR/outputs/final_classifiers/ (--prod-dir default), embeddings
# from data/byol_preciseBN/ (--byol-subdir default) -- i.e. the SAME
# production checkpoints classification_nested.ipynb Sections 3-6 already
# read, not a separate retrain.
#
# Output (per fold): $PERSIST_DIR/outputs/noise_robustness_nested_pbn/
#   _fold_parts/{image,feature}_noise_fold<k>.csv, metadata.json (written
#   once, by whichever task gets there first).
# Run jobs/sbatch_noise_robustness_nested_pbn_merge.sh AFTER all 5 array
# tasks finish to concatenate into image_noise.csv / feature_noise.csv --
# do NOT rely on array-task completion order for merging (SLURM gives no
# such guarantee), which is why merge is its own separate job, not folded
# into fold 4's task here.
#
# Resumable: skipped per-fold if both _fold_parts CSVs for that fold already
# exist (noise_robustness_nested.py itself has no such check -- it always
# recomputes and overwrites, so this guard lives here instead). This check
# itself is skipped entirely under DRY_RUN=1 (see below) -- a dry run always
# shows the command it would run, regardless of what output already exists.
#
# DRY_RUN=1: print the command this task would run, without running python,
# creating any directory, checking whether output already exists, or
# touching disk in any other way.
#
# Run `mkdir -p outputs/logs/nested_v1/noise_robustness_pbn` before
# submitting this job -- sbatch does not create missing --output/--error
# directories.

# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR overridable via env (so a DRY_RUN test
# can point this script at a scratch tree instead of the real repo/persist
# roots). Defaults unchanged.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"
export PERSIST_DIR="${SUPLAT_PERSIST_DIR}"

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-4)}"

VENV=/users/mbredber/p3_SUPLAT/.venv

cd "${SUPLAT_REPO_ROOT}"
source "${VENV}/bin/activate"

DRY_RUN="${DRY_RUN:-0}"
FOLD="${SLURM_ARRAY_TASK_ID}"

OUT_DIR="${PERSIST_DIR}/outputs/noise_robustness_nested_pbn"
PARTS_DIR="${OUT_DIR}/_fold_parts"

echo "=== noise_robustness_nested_pbn — fold ${FOLD} — $(date) ==="
echo "REPO_ROOT: ${SUPLAT_REPO_ROOT}"
echo "OUT_DIR: ${OUT_DIR}"

if [ "${DRY_RUN}" != "1" ]; then
    if [ -f "${PARTS_DIR}/image_noise_fold${FOLD}.csv" ] && [ -f "${PARTS_DIR}/feature_noise_fold${FOLD}.csv" ]; then
        echo "fold ${FOLD}: SKIP (both _fold_parts CSVs already exist)"
        exit 0
    fi
fi

CMD=(python scripts/noise_robustness_nested.py
    --fold "${FOLD}"
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
    if [ ! -f "${PARTS_DIR}/image_noise_fold${FOLD}.csv" ] || [ ! -f "${PARTS_DIR}/feature_noise_fold${FOLD}.csv" ]; then
        echo "ERROR: fold ${FOLD} finished but one or both _fold_parts CSVs are missing -- aborting." >&2
        exit 1
    fi
fi

echo "=== Done — fold ${FOLD} — $(date) ==="
