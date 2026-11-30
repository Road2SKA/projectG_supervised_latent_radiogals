#!/bin/bash
#SBATCH --job-name=label_cooccurrence
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Tests whether "FRI & FRII, not Hybrid" sources (group B) form a real
# morphological subgroup or are inconsistently-labelled hybrids. CPU-only,
# reads only labels_filtered.npy (no images, no GPU). Writes to
# results/label_cooccurrence/ — see scripts/label_cooccurrence_analysis.py
# for the full analysis plan.

source /users/mbredber/p3_SUPLAT/.venv/bin/activate
python /users/mbredber/p3_SUPLAT/scripts/label_cooccurrence_analysis.py
