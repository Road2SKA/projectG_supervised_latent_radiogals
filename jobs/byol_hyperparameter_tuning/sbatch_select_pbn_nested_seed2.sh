#!/bin/bash
#SBATCH --job-name=select_pbn_nested_seed2
#SBATCH --account=sk036
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/select_pbn/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/select_pbn/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Per-fold model selection over the precise-BN-recalibrated tuning grids
# (jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh ->
# outputs/grids_nested_seed2/heads_v1_pbn/, jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh
# -> outputs/grids_nested_seed2/knn_rf_v1_pbn/), for the 10 non-Supervised
# groups (Linear/MLP1/MLP2 x {encoder,projection}, KNN/RF x
# {encoder,projection}) -- Supervised is excluded because it doesn't read
# BYOL embeddings at all, so precise-BN recalibration can't change its
# selection; its existing selection_Supervised_fold<i>.json is reused
# unchanged (see scripts/select_nested_seed2.py's module docstring and
# jobs/sbatch_prod_supervised_nested_seed2_v1.sh).
#
# Pure CSV/JSON arithmetic over already-computed val_metrics.json files --
# no embeddings re-read, no classifiers re-fit. Writes
# outputs/grids_nested_seed2_pbn/selection_<group>_fold<i>.json -- a NEW
# sibling tree (--out-dir), never overwriting the pre-recalibration
# outputs/grids_nested_seed2/selection_<group>_fold<i>.json files, so
# scripts/compare_pbn_selection.py can diff the two afterwards.
#
# Run `mkdir -p outputs/logs/nested_v1/select_pbn` before submitting this
# job -- sbatch does not create missing --output/--error directories.
# Run strictly after jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh and
# jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh have completed (missing
# folds/configs are skipped cleanly by select_nested_seed2.py, printed not
# erred, but a fold skipped here means that fold gets no
# selection_<group>_fold<i>.json at all).

echo "START: $(date)"
export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

python scripts/select_nested_seed2.py \
    --heads-grid-dir "${PERSIST_DIR}/outputs/grids_nested_seed2/heads_v1_pbn" \
    --knn-rf-grid-dir "${PERSIST_DIR}/outputs/grids_nested_seed2/knn_rf_v1_pbn" \
    --out-dir "${PERSIST_DIR}/outputs/grids_nested_seed2_pbn" \
    --groups Linear_encoder Linear_projection MLP1_encoder MLP1_projection MLP2_encoder MLP2_projection \
             KNN_encoder KNN_projection RF_encoder RF_projection \
    ${EXTRA_ARGS:-}

echo "END: $(date)"
