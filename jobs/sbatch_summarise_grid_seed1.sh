#!/bin/bash
#SBATCH --job-name=summarise_grid_seed1
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises the seed-1 heads/supervised grids (completeness check,
# combined table, per-group best/tied/selected config). See
# scripts/summarise_grid_seed1.py. No --gres=gpu — the script never touches
# a GPU, even when building models to count trainable params.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_grid_seed1 — $(date) ==="

python scripts/summarise_grid_seed1.py

echo "=== Done — $(date) ==="
