#!/bin/bash
#SBATCH --job-name=check_label_counts
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: verifies labels_filtered.npy's row/per-class counts for
# initial_pure, fri_vs_frii and initial_multilabel against the paper's
# Table 3. See scripts/check_label_counts.py. No PERSIST_DIR needed —
# labels_filtered.npy lives at a fixed local data path, not under PERSIST_DIR.

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== check_label_counts — $(date) ==="

python scripts/check_label_counts.py

echo "=== Done — $(date) ==="
