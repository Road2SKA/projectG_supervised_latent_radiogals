#!/bin/bash
#SBATCH --job-name=backfill_smoke_fold0
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# One-fold smoke test of scripts/backfill_checkpoints_v2.py: re-runs exactly
# one head config (model=linear, sw=0.0) and the Supervised config, both for
# fold 0, and relies on the script's own hard metric check (test_macro_f1 /
# test_accuracy within 1e-9, test_probs.npy within 1e-6 max abs diff of the
# ORIGINAL run) before a checkpoint is committed. --force re-backfills even
# though these two already have a model.pt, because that model.pt was
# produced by a prior invocation that ran on the login node's GPU rather
# than through Slurm -- this run re-verifies it on an actual GPU compute
# node, matching the hardware the original production_seed2_v2 runs were
# trained on.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== backfill_smoke_fold0 — $(date) ==="
echo "Host: $(hostname)"
nvidia-smi -L

python scripts/backfill_checkpoints_v2.py \
    --fold 0 \
    --models linear supervised \
    --sw-vals 0.0 \
    --force

echo ""
echo "=== Done — $(date) ==="
