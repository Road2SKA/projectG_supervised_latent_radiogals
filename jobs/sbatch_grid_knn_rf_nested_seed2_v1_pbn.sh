#!/bin/bash
#SBATCH --job-name=grid_knn_rf_nested_seed2_v1_pbn
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/grid_knn_rf_pbn/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/grid_knn_rf_pbn/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# precise-BN sibling of sbatch_grid_knn_rf_nested_seed2_v1.sh: IDENTICAL
# 32-config KNN/RF appendix grid (same v2 axes), resolved from the SAME
# selection_v1_fold<i>.json backbone directories, but reading embeddings
# from data/byol_preciseBN/ (BYOL_SUBDIR_NAME hardcoded below) instead of
# data/byol/ -- the recalibrated tuning-view backbones (see
# scripts/list_preciseBN_backbones.py's "tuningview_fold<i>" entries, and
# jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh, which
# must have completed those 5 backbones' recalibration+extraction first --
# run this strictly after that array job).
#
# --split-mode tuning trains on train_tuning_idx_f1 (the SAME training data
# the heads grid uses, not train_sub_idx_f1 -- a like-for-like comparison is
# the whole point) and reports on val_idx_f1. KNN/RF have no early-stopping
# loop at all (a single .fit()/.predict_proba(), see train_knn_rf.py's
# module docstring), so there is no separate monitor split either way.
# --eval-test is NEVER passed (and --split-mode tuning refuses it outright
# at the code level regardless).
#
# Output tree: outputs/grids_nested_seed2/knn_rf_v1_pbn/<config>/fold_<i>/
# -- never knn_rf_v1/ -- keeps the pre-recalibration grid intact for
# audit/comparison (see scripts/compare_pbn_selection.py).
#
# Resumable: a run is skipped if its val_metrics.json already exists --
# same convention as the heads/supervised nested grids. --overwrite is
# still always passed, protecting only against a half-finished out_dir from
# a previous timed-out attempt of that exact (config, fold).
#
# --minimal-outputs (train_knn_rf.py): grid configs are never reused after
# selection -- only config.json/val_metrics.json are written, dropping
# val_probs.npy/test_probs.npy.
#
# This is an APPENDIX-ONLY addition (not part of the main selection
# pipeline's reused BYOL/head machinery) -- CPU only, no --gres=gpu.
#
# DRY_RUN=1: print every command this task would run (and which run-dir it
# resolved), without running python or touching disk.
#
# Run `mkdir -p outputs/logs/nested_v1/grid_knn_rf_pbn` before submitting
# this job -- sbatch does not create missing --output/--error directories.

# SUPLAT_PERSIST_DIR/SUPLAT_REPO_ROOT overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real persist/repo roots. Default unchanged.
export SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"

set -euo pipefail
: "${SUPLAT_PERSIST_DIR:?Set SUPLAT_PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-4)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"

source "${VENV}/bin/activate"
cd "${SUPLAT_REPO_ROOT}"
mkdir -p outputs/logs/nested_v1/grid_knn_rf_pbn

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${N_FOLDS}" ]; then
    echo "[SKIP] task ${SLURM_ARRAY_TASK_ID}: >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
    exit 0
fi
FOLD="${FOLDS_ARR[$SLURM_ARRAY_TASK_ID]}"
BYOL_SUBDIR_NAME="byol_preciseBN"

# ── INDUCTIVE switch (outputs/logs/inductive/00_audit.md) ──────────────────
if [ "${INDUCTIVE}" = "1" ]; then
    SPLITS_ROOT="${SUPLAT_PERSIST_DIR}/outputs/inductive/data_splits/2"
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/selection"
    GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/knn_rf"
else
    SPLITS_ROOT="${SUPLAT_PERSIST_DIR}/outputs/data_splits/2"
    TUNINGVIEW_ROOT="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/tuningview"
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/selection"
    GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/knn_rf"
fi
SPLITS_DIR="${SPLITS_ROOT}/cross_val_${FOLD}"
SEED=1
F_LABEL=1

mkdir -p "${GRID_DIR}"

# ── this fold's --run-dir (mirrors sbatch_grid_heads_nested_seed2_v1.sh).
#    Reorg (2026-12-08): flat lookup into grid_byol/tuningview/fold<N>/ --
#    see that script's comment for why the old sweep-tree glob/
#    PROD_BACKBONE_DIR special case is gone (tuningview/ already holds
#    each fold's backbone's data/byol_preciseBN/ arrays too). INDUCTIVE=1
#    never uses tuningview -- reads the grid-selected backbone's run dir
#    DIRECTLY and deterministically instead (see
#    outputs/logs/inductive/00_audit.md section 3c). ───────────────────────
SELECTED=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${FOLD}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${SELECTED}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${FOLD}.json" >&2
    exit 1
fi
if [ "${INDUCTIVE}" = "1" ]; then
    RUN_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/byol_runs/${SELECTED}/data_seed_2/training_seed_2/cross_val_${FOLD}"
else
    RUN_DIR="${TUNINGVIEW_ROOT}/fold${FOLD}"
fi
echo "fold ${FOLD}: selected_config=${SELECTED}  run-dir=${RUN_DIR}"

# ── grid definitions (MUST stay in sync with jobs/sbatch_grid_knn_rf_seed1_v2.sh
#    / scripts/summarise_grid_seed1.py's expected_knn_names_v2()/
#    expected_rf_names_v2()) ─────────────────────────────────────────────────
INPUTS=("encoder" "projection")
KNN_KS=(5 10 20 50)
KNN_WEIGHTS=("uniform" "distance")
RF_N_ESTIMATORS=(200 500)
RF_MAX_DEPTHS=("none" "20")
RF_MIN_SAMPLES_LEAFS=(1 5)

echo "=== grid_knn_rf_nested_seed2_v1 — fold ${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "GRID_DIR:   ${GRID_DIR}"

N=0
TOTAL=32

run_one() {
    local NAME="$1"; shift
    local OUT_DIR="${GRID_DIR}/${NAME}/fold_${FOLD}"
    N=$((N + 1))
    if [ -f "${OUT_DIR}/val_metrics.json" ]; then
        echo "[${N}/${TOTAL}] ${NAME} fold=${FOLD}  SKIP (val_metrics.json already exists)"
        return
    fi
    CMD=(python scripts/train_knn_rf.py
        --run-dir           "${RUN_DIR}"
        --byol-subdir-name  "${BYOL_SUBDIR_NAME}"
        --splits-dir        "${SPLITS_DIR}"
        --split-mode        tuning
        --f                 "${F_LABEL}"
        --seed              "${SEED}"
        --out-dir           "${OUT_DIR}"
        --overwrite
        --minimal-outputs
        "$@"
    )
    echo "[${N}/${TOTAL}] ${NAME} fold=${FOLD}"
    echo "[CMD] ${CMD[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
        if [ ! -f "${OUT_DIR}/val_metrics.json" ]; then
            echo "ERROR: ${NAME} fold=${FOLD} finished but ${OUT_DIR}/val_metrics.json is missing -- aborting." >&2
            exit 1
        fi
    fi
}

# ── KNN: 2 input x 4 k x 2 weights = 16 configs ─────────────────────────────
for INPUT in "${INPUTS[@]}"; do
    for K in "${KNN_KS[@]}"; do
        for WEIGHTS in "${KNN_WEIGHTS[@]}"; do
            run_one "knn_${INPUT}_k${K}_w${WEIGHTS}" \
                --input "${INPUT}" --classifier knn --k "${K}" --weights "${WEIGHTS}"
        done
    done
done

# ── RF: 2 input x 2 n_estimators x 2 max_depth x 2 min_samples_leaf = 16 configs ──
for INPUT in "${INPUTS[@]}"; do
    for N_EST in "${RF_N_ESTIMATORS[@]}"; do
        for MAX_DEPTH in "${RF_MAX_DEPTHS[@]}"; do
            for MIN_LEAF in "${RF_MIN_SAMPLES_LEAFS[@]}"; do
                run_one "rf_${INPUT}_n${N_EST}_d${MAX_DEPTH}_l${MIN_LEAF}" \
                    --input "${INPUT}" --classifier rf --n-estimators "${N_EST}" \
                    --max-depth "${MAX_DEPTH}" --min-samples-leaf "${MIN_LEAF}"
            done
        done
    done
done

echo "=== Done — fold ${FOLD} — $(date) ==="
