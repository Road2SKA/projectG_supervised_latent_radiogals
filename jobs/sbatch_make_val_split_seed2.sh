#!/bin/bash
#SBATCH --job-name=make_val_split_seed2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Carves train_sub_idx_f{f}.npy / val_idx_f{f}.npy out of each seed-2 CV
# fold's labelled_train_idx_f{f}.npy, for every (fold, f) pair — see
# scripts/make_val_split_cv.py. CPU only.
#
# PERSIST_DIR here is just a bash convenience variable for building paths —
# unlike train_head.py/train_supervised.py, make_val_split_cv.py takes
# --split-dir as an explicit CLI arg and does NOT read a PERSIST_DIR env
# var, so this is deliberately not `export`ed.
#
# Path gotcha: seed-2's data_splits live at
#   $PERSIST_DIR/outputs/data_splits/2/cross_val_<i>/
# i.e. INSIDE outputs/ — NOT at $PERSIST_DIR/data_splits/2 (sibling of
# outputs/), which is where seed-1's splits landed this session. The two
# seeds' splits were produced under different --output-dir conventions;
# verified by inode-matching against /users/mbredber/p3_SUPLAT/outputs/data_splits/2/
# (that "outputs" is itself a symlink to $PERSIST_DIR/outputs).

PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT
SPLITS_BASE="${PERSIST_DIR}/outputs/data_splits/2"
DATA_SEED=2

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

FOLDS=(0 1 2 3 4)
FRACS=("0.05" "0.1" "0.25" "0.5" "1")

echo "=== make_val_split_seed2 — $(date) ==="
echo "SPLITS_BASE: ${SPLITS_BASE}"

for FOLD in "${FOLDS[@]}"; do
    FOLD_DIR="${SPLITS_BASE}/cross_val_${FOLD}"
    for F in "${FRACS[@]}"; do
        # Skip (rather than let make_val_split_cv.py's own refuse-to-overwrite
        # check kill the whole `set -e` loop) if this (fold, f) is already done —
        # lets this script be resubmitted safely after a partial run.
        if [ -f "${FOLD_DIR}/train_sub_idx_f${F}.npy" ] && [ -f "${FOLD_DIR}/val_idx_f${F}.npy" ]; then
            echo "[fold ${FOLD} f=${F}] SKIP (train_sub_idx_f${F}.npy / val_idx_f${F}.npy already exist)"
            continue
        fi

        echo "[fold ${FOLD} f=${F}] running ..."
        python scripts/make_val_split_cv.py \
            --split-dir "${FOLD_DIR}" \
            --data-seed "${DATA_SEED}" \
            --f "${F}"
    done
done

echo "=== Done — $(date) ==="
