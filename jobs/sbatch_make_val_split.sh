#!/bin/bash
#SBATCH --job-name=make_val_split
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Carves train_sub_idx.npy / val_idx.npy out of data_splits/1/train_idx.npy
# (the seed-1 split written by sbatch_byol_seed1_sw0.sh), stratified on
# initial_pure. See scripts/make_val_split.py.

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT
SPLIT_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT/data_splits/1
DATA_SEED=1

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== make_val_split  split-dir=${SPLIT_DIR}  data-seed=${DATA_SEED} — $(date) ==="

python scripts/make_val_split.py \
    --split-dir "${SPLIT_DIR}" \
    --data-seed "${DATA_SEED}"

echo "=== Done — $(date) ==="
