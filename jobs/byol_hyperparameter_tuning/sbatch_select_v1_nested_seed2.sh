#!/bin/bash
#SBATCH --job-name=select_v1_nested_seed2
#SBATCH --account=sk036
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Re-derives model selection for scripts/hyperparameter_sweep/
# score_nested_seed2.py's nested-CV BYOL sweep, restricted to the 16
# VICReg-ON ("v1") configs -- VICReg is fixed ON as a design choice (sw>0
# final backbones showed VICReg-off collapses under supervision; see
# claude/handover-nested-cv.md item 6). Pure CSV/JSON arithmetic over the
# already-computed lr_encoder_f1_table.csv -- no embeddings are re-read, no
# classifiers are re-fit. Writes selection_v1_fold<i>.json next to (and
# without touching) score_nested_seed2.py's own selection_fold<i>.json.

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

python scripts/hyperparameter_sweep/select_v1_nested_seed2.py ${EXTRA_ARGS:-}

echo "END: $(date)"
