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
# This is an APPENDIX-ONLY addition (not part of the main selection
# pipeline's reused BYOL/head machinery) -- CPU only, no --gres=gpu.
#
# DRY_RUN=1: print every command this task would run (and which run-dir it
# resolved), without running python or touching disk.
#
# Run `mkdir -p outputs/logs/nested_v1/grid_knn_rf_pbn` before submitting
# this job -- sbatch does not create missing --output/--error directories.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-4)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs/nested_v1/grid_knn_rf_pbn

DRY_RUN="${DRY_RUN:-0}"
FOLD="${SLURM_ARRAY_TASK_ID}"
BYOL_SUBDIR_NAME="byol_preciseBN"

SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
SWEEP_RUNS_ROOT="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/byol_runs"
SCORING_DIR="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/scoring"
PROD_BACKBONE_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"
PROD_RUN_NAME="pd128_qext_v1_wd1e-3_lrconst"
GRID_DIR="${PERSIST_DIR}/outputs/grids_nested_seed2/knn_rf_v1_pbn"
SPLITS_DIR="${SPLITS_ROOT}/cross_val_${FOLD}"
SEED=1
F_LABEL=1

mkdir -p "${GRID_DIR}"

# ── this fold's --run-dir (mirrors sbatch_grid_heads_nested_seed2_v1.sh) ──
SELECTED=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${FOLD}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${SELECTED}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${FOLD}.json" >&2
    exit 1
fi
if [ "${SELECTED}" = "${PROD_RUN_NAME}" ]; then
    BASE_RUN_DIR="${PROD_BACKBONE_DIR}"
else
    BASE_RUN_DIR=$(ls -dt "${SWEEP_RUNS_ROOT}/${SELECTED}_"* 2>/dev/null | head -1)
    if [ -z "${BASE_RUN_DIR}" ]; then
        echo "ERROR: could not find run dir matching ${SWEEP_RUNS_ROOT}/${SELECTED}_* for fold ${FOLD}" >&2
        exit 1
    fi
fi
RUN_DIR="${BASE_RUN_DIR}/cross_val_${FOLD}"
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
