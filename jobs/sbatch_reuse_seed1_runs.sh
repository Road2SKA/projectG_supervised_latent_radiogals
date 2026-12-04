#!/bin/bash
#SBATCH --job-name=reuse_seed1_runs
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

# One-off bootstrap for the seed-1 v2 head grid (jobs/sbatch_grid_heads_seed1_v2.sh):
# copies the 36 outputs/grids_seed1_test/heads/*_lr1e-3_* runs straight into
# their outputs/grids_seed1_v2/heads/<...>_lr1e-3_..._bs256_schnone/seed_1/
# locations instead of retraining them -- see scripts/reuse_seed1_runs.py's
# module docstring for why this is safe for heads and NOT done for
# supervised. CPU-only: pure file copying, no GPU needed.
#
# Run this BEFORE jobs/sbatch_grid_heads_seed1_v2.sh, which skips any config
# whose test_metrics.json already exists -- so these 36 won't be retrained.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== reuse_seed1_runs — $(date) ==="
python scripts/reuse_seed1_runs.py
echo "=== Done — $(date) ==="
