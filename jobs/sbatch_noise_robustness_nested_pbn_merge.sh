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
# DRY_RUN=1: print the command without running python, creating any
# directory, or touching disk in any other way.
#
# Run `mkdir -p outputs/logs/nested_v1/noise_robustness_pbn` before
# submitting this job -- sbatch does not create missing --output/--error
# directories (same directory sbatch_noise_robustness_nested_pbn.sh uses).

# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR overridable via env (so a DRY_RUN test
# can point this script at a scratch tree instead of the real repo/persist
# roots). Defaults unchanged.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"
export PERSIST_DIR="${SUPLAT_PERSIST_DIR}"

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv

cd "${SUPLAT_REPO_ROOT}"
source "${VENV}/bin/activate"

DRY_RUN="${DRY_RUN:-0}"

echo "=== noise_robustness_nested_pbn_merge — $(date) ==="
echo "REPO_ROOT: ${SUPLAT_REPO_ROOT}"
echo "PERSIST_DIR: ${PERSIST_DIR}"

CMD=(python scripts/noise_robustness_nested.py --merge)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
fi

echo "=== Done — $(date) ==="
