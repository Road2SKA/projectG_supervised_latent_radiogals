#!/bin/bash
#SBATCH --job-name=summarise_grid_seed1_v2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises the seed-1 v2 heads/supervised grids (grids_seed1_v2/
# — 432 head + 72 supervised configs, each trained at seeds 1,2,3, see
# jobs/sbatch_grid_heads_seed1_v2.sh / jobs/sbatch_grid_supervised_seed1_v2.sh),
# selecting on test macro F1 (--metric test) averaged across the 3 seeds
# (--seeds 1,2,3). See scripts/summarise_grid_seed1.py's run_v2() path.
# No --gres=gpu — the script never touches a GPU, even when building models
# to count trainable params.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_grid_seed1_v2 — $(date) ==="

python scripts/summarise_grid_seed1.py --grid-dir grids_seed1_v2 --metric test --seeds 1,2,3

GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_v2"

echo ""
echo "=== grid_summary.csv (first 20 lines) ==="
head -n 20 "${GRID_DIR}/grid_summary.csv"

echo ""
echo "=== selection.json ==="
cat "${GRID_DIR}/selection.json"

echo ""
echo "=== table_selected.tex ==="
cat "${GRID_DIR}/table_selected.tex"

echo ""
echo "=== table_tied.tex ==="
cat "${GRID_DIR}/table_tied.tex"

echo "=== Done — $(date) ==="
