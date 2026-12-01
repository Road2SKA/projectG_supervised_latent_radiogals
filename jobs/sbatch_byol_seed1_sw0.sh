#!/bin/bash
#SBATCH --job-name=byol_seed1_sw0
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Single-seed BYOL baseline: training-seed=1, data-seed=1, sw=0.0, f=1.0, 300 epochs.
# Recipe "pd128_qext_v1_wd1e-3_lrconst" — same hyperparameters as the sw=0.0
# cell of jobs/sbatch_byol_cv5.sh, but a plain 70/30 split (no --cross-val)
# and training/data seed 1 instead of 2.
#
# PERSIST_DIR: set this before submitting. train_byol.py derives
# data_splits/ from the parent of --output-dir, so with
# --output-dir "$PERSIST_DIR/outputs", data_splits/1/ lands in
# "$PERSIST_DIR/data_splits/1/".
PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR before submitting}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1"

echo "=== ${RUN_NAME}  training-seed=1  data-seed=1 — $(date) ==="
echo "Node: ${SLURMD_NODENAME:-local}  GPU: ${CUDA_VISIBLE_DEVICES:-?}"
echo "PERSIST_DIR: ${PERSIST_DIR}"

python scripts/train_byol.py \
    --run-name "$RUN_NAME" \
    --model-type efficientnet-b0 \
    --projector mlp \
    --projection-dim 128 \
    --augmentation quart_ext \
    --vicreg-var-weight 2.0 \
    --vicreg-cov-weight 0.2 \
    --vicreg-gamma 0.25 \
    --weight-decay 0.001 \
    --lr-schedule constant \
    --ema-decay 0.996 \
    --weighting closest \
    --batch-size 512 \
    --epochs 300 \
    --lr 3e-4 \
    --num-workers 4 \
    --training-seed 1 \
    --data-seed 1 \
    --supervision-weight 0.0 \
    --f-label 1.0 \
    --output-dir "$PERSIST_DIR/outputs" \
    --no-timestamp

echo "=== Done — $(date) ==="
