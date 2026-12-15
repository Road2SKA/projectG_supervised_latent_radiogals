#!/bin/bash
#SBATCH --job-name=check_notebook_rename
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/notebook_rename/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/notebook_rename/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Verifies the "v2" label rename in notebooks/classification_nested.ipynb:
#   1. static token-stream check (old source snapshot vs. renamed notebook,
#      inverse-mapped) -- scripts/check_notebook_rename.py
#   2. executes a scratch copy of the renamed notebook with OUT_DIR
#      redirected to outputs/logs/notebook_rename/run/ (never touches
#      outputs/notebook_nested_pbn/), then compares its text outputs/CSVs/
#      figures against the current notebook's cached outputs and against
#      outputs/notebook_nested_pbn/.
#
# Run `mkdir -p outputs/logs/notebook_rename/run` before submitting this job
# (already done when this script was written).
#
# Full report: outputs/logs/notebook_rename/report.md

set -euo pipefail

VENV=/users/mbredber/p3_SUPLAT/.venv
cd /users/mbredber/p3_SUPLAT
source "$VENV/bin/activate"

python scripts/check_notebook_rename.py
