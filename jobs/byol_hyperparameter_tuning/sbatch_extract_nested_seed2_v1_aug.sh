#!/bin/bash
#SBATCH --job-name=extract_nested_seed2_v1_aug
#SBATCH --account=sk036
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Fills a gap that broke jobs/sbatch_grid_heads_nested_seed2_v1.sh's
# --aug quart_ext_nonoise runs: train_head.py needs a precomputed
# labelled_train_{encodings,projections}_aug-quart_ext_nonoise.npy per
# (run-dir, fold) whenever --aug != off, and jobs/sbatch_extract_seed2_aug.sh
# only ever extracted those for the production tree
# (outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/...) -- it never
# touched outputs/hyperparameter_tuning_nested_seed2/byol_runs/ (the other
# 31-config nested sweep tree), where the heads grid's own per-fold
# selection_v1_fold<i>.json can ALSO point. Folds 0/3 currently select
# pd128_qext_v1_wd1e-3_lrstep from that sweep tree, which has never had this
# extraction run -- that's the FileNotFoundError
# (.../pd128_qext_v1_wd1e-3_lrstep_.../cross_val_0/data/byol/
# labelled_train_encodings_aug-quart_ext_nonoise.npy) from
# jobs/sbatch_grid_heads_nested_seed2_v1.sh job 5545124.
#
# One array task per fold (0-4): resolve that fold's v1-selected config via
# selection_v1_fold<i>.json (same resolution as
# jobs/sbatch_grid_heads_nested_seed2_v1.sh / select_v1_nested_seed2.py's
# REUSED_RUN_NAME/PROD_BACKBONE_DIR special case), then run
# extract_cv_projections.py --augmentation quart_ext_nonoise --k-views 10 on
# JUST that fold. Idempotent: skipped if the aug-encodings file already
# exists for that (run-dir, fold) -- so for folds 1/2/4 (which currently
# resolve to the already-extracted production backbone) this is a instant
# no-op, and only folds 0/3 do real work right now. Re-running after a
# different v1 selection would transparently extract whatever backbone is
# selected then, without editing this script.
#
# --f-label 1: every (run, fold) this script can ever target is a sw=0/f=1
# nested-sweep backbone (score_nested_seed2.py's own selection metric is
# always computed at f=1) -- same as sbatch_grid_heads_nested_seed2_v1.sh's
# F_LABEL.
#
# DRY_RUN=1: print the planned extract_cv_projections.py command (or which
# run/fold is already extracted) without running python or touching disk.

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
FOLD="${SLURM_ARRAY_TASK_ID}"

SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
SWEEP_RUNS_ROOT="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/byol_runs"
SCORING_DIR="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/scoring"
PROD_BACKBONE_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"
PROD_RUN_NAME="pd128_qext_v1_wd1e-3_lrconst"
AUG="quart_ext_nonoise"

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
    RUN_DIR="${PROD_BACKBONE_DIR}"
else
    RUN_DIR=$(ls -dt "${SWEEP_RUNS_ROOT}/${SELECTED}_"* 2>/dev/null | head -1)
    if [ -z "${RUN_DIR}" ]; then
        echo "ERROR: could not find run dir matching ${SWEEP_RUNS_ROOT}/${SELECTED}_* for fold ${FOLD}" >&2
        exit 1
    fi
fi
echo "fold=${FOLD}  selected_config=${SELECTED}  run-dir=${RUN_DIR}"

AUG_ENC="${RUN_DIR}/cross_val_${FOLD}/data/byol/labelled_train_encodings_aug-${AUG}.npy"
if [ -f "${AUG_ENC}" ]; then
    echo "[SKIP] fold=${FOLD} config=${SELECTED}: ${AUG_ENC} already exists"
    echo "END: $(date)"
    exit 0
fi

CMD=(python scripts/extract_cv_projections.py
    --run-dir        "${RUN_DIR}"
    --data-dir       data/preprocessed/lotss
    --splits-dir     "${SPLITS_ROOT}"
    --f-label        1.0
    --augmentation   "${AUG}"
    --folds          "${FOLD}"
    --k-views        10
    --aug-seed-base  1000
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
    if [ ! -f "${AUG_ENC}" ]; then
        echo "ERROR: extraction finished but ${AUG_ENC} is missing -- aborting." >&2
        exit 1
    fi
fi

echo "END: $(date)"
