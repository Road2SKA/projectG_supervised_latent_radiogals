#!/bin/bash
#SBATCH --job-name=diagnose_quart_ext
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Diagnoses the quart_ext augmentation pipeline against the seed-1/sw=0/f=1.0
# BYOL checkpoint (same RUN_DIR as jobs/sbatch_extract_seed1.sh):
#   1. pixel statistics of x1 (clean) vs x1_trans (full quart_ext)
#   2. mean cosine similarity of the encoding vs. the clean encoding, for
#      each quart_ext component in isolation, the full pipeline, and a
#      clean-vs-clean determinism sanity check (must be 1.0).
# 500 training images (first 500 of train_index.npy), fixed seed.
# See scripts/diagnose_quart_ext.py.

PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

RUN_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_1/training_seed_1"

echo "=== diagnose_quart_ext — $(date) ==="
echo "RUN_DIR: ${RUN_DIR}"

python scripts/diagnose_quart_ext.py \
    --run-dir "${RUN_DIR}" \
    --data-dir data/preprocessed/lotss \
    --n-images 500 \
    --seed 42

echo "=== Done — $(date) ==="
