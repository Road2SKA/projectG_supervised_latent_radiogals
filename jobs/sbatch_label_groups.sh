#!/bin/bash
#SBATCH --job-name=label_groups
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Extends scripts/label_cooccurrence_analysis.py to all 8 FRI/FRII/Hybrid/
# Unknown/no-label groups (A-H) and adds annotation-independent tests
# (catalogue/image properties, BYOL w_sup=0 latent-space geometry).
# CPU-only: loads images_filtered.npy (~60MB) and the sw=0.0 BYOL
# projections for 5 CV folds, runs 10000-shuffle permutation tests x3 and a
# full-sample 10-NN query. Writes to results/label_groups/ — see
# scripts/label_groups_analysis.py for the full analysis plan.

source /users/mbredber/p3_SUPLAT/.venv/bin/activate
python /users/mbredber/p3_SUPLAT/scripts/label_groups_analysis.py
