#!/bin/bash
# Execute notebooks/classification_nested.ipynb in place via nbconvert.
# No GPU needed (no torch usage; UMAP/sklearn are CPU-only).
# Run `mkdir -p outputs/logs/nested_v1/notebook` before submitting if it
# doesn't already exist (sbatch does not create missing output dirs).
#SBATCH --job-name=classification_nested
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/notebook/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/notebook/%x-%j.err
#SBATCH --partition=normal
#SBATCH --account=sk036
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

set -euo pipefail
cd /users/mbredber/p3_SUPLAT
source .venv/bin/activate

jupyter nbconvert --to notebook --execute --inplace notebooks/classification_nested.ipynb
