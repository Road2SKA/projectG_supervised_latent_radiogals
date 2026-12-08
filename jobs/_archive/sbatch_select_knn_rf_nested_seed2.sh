#!/bin/bash
#SBATCH --job-name=select_knn_rf_nested_seed2
#SBATCH --account=sk036
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Per-fold model selection for the 4 KNN/RF appendix groups
# (KNN_encoder, KNN_projection, RF_encoder, RF_projection), from
# outputs/grids_nested_seed2/knn_rf_v1/ (jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh,
# already completed for all 5 folds as job 5553674). Pure CSV/JSON
# arithmetic over already-computed val_metrics.json files -- no embeddings
# re-read, no classifiers re-fit. Writes
# outputs/grids_nested_seed2/selection_<group>_fold<i>.json, same schema/
# location as the heads/supervised groups' own selections (see
# scripts/select_nested_seed2.py's module docstring) -- used next by
# the KNN/RF production job to pick each fold's final hyperparameters.

echo "START: $(date)"
export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

python scripts/select_nested_seed2.py --groups KNN_encoder KNN_projection RF_encoder RF_projection ${EXTRA_ARGS:-}

echo "END: $(date)"
