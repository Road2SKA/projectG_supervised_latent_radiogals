#!/bin/bash
#SBATCH --job-name=summarise_production_seed2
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

# CPU-only: summarises outputs/production_seed2/ (jobs/sbatch_prod_heads_seed2.sh
# + jobs/sbatch_prod_supervised_seed2.sh results) into long.csv/means.csv/
# paired.csv under outputs/production_seed2/summary/. See
# scripts/summarise_production_seed2.py. No --gres=gpu — just reads JSON
# and writes CSV.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_production_seed2 — $(date) ==="

python scripts/summarise_production_seed2.py

echo "=== Done — $(date) ==="
