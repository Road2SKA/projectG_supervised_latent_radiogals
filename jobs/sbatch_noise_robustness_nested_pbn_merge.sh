#!/bin/bash
#SBATCH --job-name=noise_robustness_nested_pbn_merge
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/noise_robustness_pbn/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/noise_robustness_pbn/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Concatenates the 5 per-fold _fold_parts CSVs written by
# jobs/sbatch_noise_robustness_nested_pbn.sh into
# $PERSIST_DIR/outputs/noise_robustness_nested_pbn/{image,feature}_noise.csv
# (scripts/noise_robustness_nested.py --merge). Submit this ONLY after all
# 5 array tasks of that job have completed -- it does not wait or check for
# them itself.
#
# CPU-only, no GPU needed (pure pandas concat).
#
# DRY_RUN=1: print the command without running python or touching disk.
#
# Run `mkdir -p outputs/logs/nested_v1/noise_robustness_pbn` before
# submitting this job -- sbatch does not create missing --output/--error
# directories (same directory sbatch_noise_robustness_nested_pbn.sh uses).

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs/nested_v1/noise_robustness_pbn

DRY_RUN="${DRY_RUN:-0}"

echo "=== noise_robustness_nested_pbn_merge — $(date) ==="

CMD=(python scripts/noise_robustness_nested.py --merge)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
fi

echo "=== Done — $(date) ==="
