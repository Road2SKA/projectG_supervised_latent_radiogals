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
# outputs/grid_classifiers/heads/, jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh
# -> outputs/grid_classifiers/knn_rf/), for the 10 non-Supervised
# groups (Linear/MLP1/MLP2 x {encoder,projection}, KNN/RF x
# {encoder,projection}) -- Supervised is excluded because it doesn't read
# BYOL embeddings at all, so precise-BN recalibration can't change its
# selection; its existing selection_Supervised_fold<i>.json is reused
# unchanged (see scripts/select_nested_seed2.py's module docstring and
# jobs/sbatch_prod_supervised_nested_seed2_v1.sh). This same LI-BYOL-only
# restriction applies in INDUCTIVE=1 mode too -- supervised is never
# rerun there either.
#
# Pure CSV/JSON arithmetic over already-computed val_metrics.json files --
# no embeddings re-read, no classifiers re-fit. Writes
# outputs/grid_classifiers/selection/selection_<group>_fold<i>.json -- a NEW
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
#
# DRY_RUN=1: print the select_nested_seed2.py command without running it.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- same 10
#   LI-BYOL groups, outputs/grid_classifiers/{heads,knn_rf,selection}.
# INDUCTIVE=1: outputs/inductive/grid_classifiers/{heads,knn_rf,selection},
#   --folds $FOLDS appended (EXTRA_ARGS still appended after that, so a
#   caller can still override).

echo "START: $(date)"
export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"

if [ "${INDUCTIVE}" = "1" ]; then
    HEADS_GRID_DIR="${PERSIST_DIR}/outputs/inductive/grid_classifiers/heads"
    KNN_RF_GRID_DIR="${PERSIST_DIR}/outputs/inductive/grid_classifiers/knn_rf"
    OUT_DIR="${PERSIST_DIR}/outputs/inductive/grid_classifiers/selection"
else
    HEADS_GRID_DIR="${PERSIST_DIR}/outputs/grid_classifiers/heads"
    KNN_RF_GRID_DIR="${PERSIST_DIR}/outputs/grid_classifiers/knn_rf"
    OUT_DIR="${PERSIST_DIR}/outputs/grid_classifiers/selection"
fi

CMD=(python scripts/select_nested_seed2.py
    --heads-grid-dir "${HEADS_GRID_DIR}"
    --knn-rf-grid-dir "${KNN_RF_GRID_DIR}"
    --out-dir "${OUT_DIR}"
    --groups Linear_encoder Linear_projection MLP1_encoder MLP1_projection MLP2_encoder MLP2_projection
             KNN_encoder KNN_projection RF_encoder RF_projection
)
if [ "${INDUCTIVE}" = "1" ]; then
    CMD+=(--folds "${FOLDS_ARR[@]}")
fi

echo "[CMD] ${CMD[*]} ${EXTRA_ARGS:-}"
if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}" ${EXTRA_ARGS:-}
fi

echo "END: $(date)"
