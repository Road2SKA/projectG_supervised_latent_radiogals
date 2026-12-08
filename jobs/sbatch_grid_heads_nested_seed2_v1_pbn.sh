#!/bin/bash
#SBATCH --job-name=grid_heads_nested_seed2_v1_pbn
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/grid_heads_pbn/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/grid_heads_pbn/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# precise-BN sibling of sbatch_grid_heads_nested_seed2_v1.sh: IDENTICAL
# 432-config heads grid x 5 outer folds, resolved from the SAME
# selection_v1_fold<i>.json backbone directories, but reading embeddings
# from data/byol_preciseBN/ (BYOL_SUBDIR_NAME hardcoded below, not an env
# override) instead of data/byol/ -- i.e. the recalibrated tuning-view
# backbones (see scripts/list_preciseBN_backbones.py's "tuningview_fold<i>"
# entries, and jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh
# which must have completed those 5 backbones' recalibration+extraction
# first -- this job's pre-flight is just train_head.py's own FileNotFoundError
# on labelled_train_*.npy, so run this strictly after that array job).
#
# Writes to its OWN grid dir (GRID_DIR below: heads_v1_pbn), never
# heads_v1/ -- keeps the pre-recalibration grid intact for audit/comparison
# (see scripts/compare_pbn_selection.py).
#
# --split-mode tuning trains on train_tuning_idx_f1, early-stops on
# earlystop_tuning_idx_f1, reports the selection macro F1 on val_idx_f1 --
# see scripts/train_head.py's --split-mode help. --eval-test is NEVER
# passed (and --split-mode tuning refuses it outright at the code level
# regardless).
#
# Resumable: a run is skipped if its val_metrics.json already exists --
# same convention as jobs/sbatch_grid_supervised_nested_seed2.sh.
#
# DRY_RUN=1: print every command this task would run (and which run-dir it
# resolved per fold), without running python or touching disk.
# SMOKE_ONE=1: restrict to exactly one (config, fold) run -- config 0,
# fold 0 -- for a quick end-to-end pipeline check.
#
# Run `mkdir -p outputs/logs/nested_v1/grid_heads_pbn` before submitting
# this job -- sbatch does not create missing --output/--error directories.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-7)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs/nested_v1/grid_heads_pbn

DRY_RUN="${DRY_RUN:-0}"
BYOL_SUBDIR_NAME="byol_preciseBN"

SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
SWEEP_RUNS_ROOT="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/byol_runs"
SCORING_DIR="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/scoring"
PROD_BACKBONE_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"
PROD_RUN_NAME="pd128_qext_v1_wd1e-3_lrconst"
GRID_DIR="${PERSIST_DIR}/outputs/grids_nested_seed2/heads_v1_pbn"
SEED=1
F_LABEL=1
FOLDS=(0 1 2 3 4)

mkdir -p "${GRID_DIR}"

# ── per-fold --run-dir: that fold's v1-selected config's sw=0/f=1 backbone,
#    resolved fresh (mirrors select_v1_nested_seed2.py's own resolution
#    logic, same REUSED_RUN_NAME/PROD_BACKBONE_DIR special case). ──────────
declare -A FOLD_RUN_DIR
for FOLD in "${FOLDS[@]}"; do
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
    FOLD_RUN_DIR[$FOLD]="${BASE_RUN_DIR}/cross_val_${FOLD}"
    echo "fold ${FOLD}: selected_config=${SELECTED}  run-dir=${FOLD_RUN_DIR[$FOLD]}"
done

# ── grid definitions (MUST stay in sync with jobs/sbatch_grid_heads_nested_seed2.sh
#    / jobs/sbatch_grid_heads_seed1_v2.sh / jobs/sbatch_grid_supervised_nested_seed2.sh)
#    -- "BATCH" outermost for the same time-margin reason as those scripts. ─
BATCHES=(64 256)
SCHEDULERS=("none" "plateau")
HIDDENS=(""    "256"  "512,256")
HIDDEN_TAGS=("lin" "h256" "h512-256")
INPUTS=("encoder" "projection")
AUGS=("off" "quart_ext_nonoise")
LRS=("3e-4" "1e-3" "3e-3")
WDS=("0" "1e-2" "1e-1")

# ── enumerate all 432 (hyperparameter, not fold) combinations, in a fixed,
#    deterministic order every array task re-derives identically. ──────────
CONFIG_NAMES=()
CONFIG_HIDDENS=()
CONFIG_INPUTS=()
CONFIG_AUGS=()
CONFIG_LRS=()
CONFIG_WDS=()
CONFIG_BATCHES=()
CONFIG_SCHEDULERS=()
for BATCH in "${BATCHES[@]}"; do
    for SCHEDULER in "${SCHEDULERS[@]}"; do
        for h_idx in "${!HIDDENS[@]}"; do
            HIDDEN="${HIDDENS[$h_idx]}"
            HTAG="${HIDDEN_TAGS[$h_idx]}"
            for INPUT in "${INPUTS[@]}"; do
                for AUG in "${AUGS[@]}"; do
                    for LR in "${LRS[@]}"; do
                        for WD in "${WDS[@]}"; do
                            CONFIG_NAMES+=("${HTAG}_${INPUT}_${AUG}_lr${LR}_wd${WD}_bs${BATCH}_sch${SCHEDULER}")
                            CONFIG_HIDDENS+=("${HIDDEN}")
                            CONFIG_INPUTS+=("${INPUT}")
                            CONFIG_AUGS+=("${AUG}")
                            CONFIG_LRS+=("${LR}")
                            CONFIG_WDS+=("${WD}")
                            CONFIG_BATCHES+=("${BATCH}")
                            CONFIG_SCHEDULERS+=("${SCHEDULER}")
                        done
                    done
                done
            done
        done
    done
done

N_CONFIGS_TOTAL=${#CONFIG_NAMES[@]}
N_ARRAY_TASKS=8
if [ "${N_CONFIGS_TOTAL}" -ne 432 ]; then
    echo "ERROR: built ${N_CONFIGS_TOTAL} configs, expected 432 -- aborting." >&2
    exit 1
fi
if [ $(( N_CONFIGS_TOTAL % N_ARRAY_TASKS )) -ne 0 ]; then
    echo "ERROR: ${N_CONFIGS_TOTAL} configs does not divide evenly into ${N_ARRAY_TASKS} array tasks." >&2
    exit 1
fi
CONFIGS_PER_TASK=$(( N_CONFIGS_TOTAL / N_ARRAY_TASKS ))   # 54
TASK_START=$(( SLURM_ARRAY_TASK_ID * CONFIGS_PER_TASK ))
TASK_END=$(( TASK_START + CONFIGS_PER_TASK ))             # exclusive

if [ "${SMOKE_ONE:-0}" = "1" ]; then
    TASK_START=0
    TASK_END=1
    FOLDS=(0)
    echo "SMOKE_ONE=1: restricting to config 0 (${CONFIG_NAMES[0]}), fold 0 only"
fi

echo "=== grid_heads_nested_seed2_v1 — task ${SLURM_ARRAY_TASK_ID} — $(date) ==="
echo "SPLITS_ROOT:    ${SPLITS_ROOT}"
echo "GRID_DIR:       ${GRID_DIR}"
echo "Config range:   [${TASK_START}, ${TASK_END}) of ${N_CONFIGS_TOTAL}, x ${#FOLDS[@]} folds"

N_RUN_THIS_TASK=0
for (( config_idx = TASK_START; config_idx < TASK_END; config_idx++ )); do
    NAME="${CONFIG_NAMES[$config_idx]}"
    for FOLD in "${FOLDS[@]}"; do
        RUN_DIR="${FOLD_RUN_DIR[$FOLD]}"
        SPLITS_DIR="${SPLITS_ROOT}/cross_val_${FOLD}"
        OUT_DIR="${GRID_DIR}/${NAME}/fold_${FOLD}"

        if [ -f "${OUT_DIR}/val_metrics.json" ]; then
            echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} fold=${FOLD}  SKIP (val_metrics.json already exists)"
            continue
        fi

        CMD=(python scripts/train_head.py
            --run-dir           "${RUN_DIR}"
            --byol-subdir-name  "${BYOL_SUBDIR_NAME}"
            --splits-dir        "${SPLITS_DIR}"
            --input             "${CONFIG_INPUTS[$config_idx]}"
            --hidden            "${CONFIG_HIDDENS[$config_idx]}"
            --aug               "${CONFIG_AUGS[$config_idx]}"
            --lr                "${CONFIG_LRS[$config_idx]}"
            --wd                "${CONFIG_WDS[$config_idx]}"
            --seed              "${SEED}"
            --batch-size        "${CONFIG_BATCHES[$config_idx]}"
            --scheduler         "${CONFIG_SCHEDULERS[$config_idx]}"
            --split-mode        tuning
            --f                 "${F_LABEL}"
            --out-dir           "${OUT_DIR}"
            --overwrite
        )

        echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} fold=${FOLD}  run-dir=${RUN_DIR}"
        echo "[CMD] ${CMD[*]}"

        if [ "${DRY_RUN}" != "1" ]; then
            "${CMD[@]}"
            if [ ! -f "${OUT_DIR}/val_metrics.json" ]; then
                echo "ERROR: ${NAME} fold=${FOLD} training finished but ${OUT_DIR}/val_metrics.json is missing -- aborting." >&2
                exit 1
            fi
            N_RUN_THIS_TASK=$((N_RUN_THIS_TASK + 1))
        fi
    done
done

echo "=== Done — task ${SLURM_ARRAY_TASK_ID} ran ${N_RUN_THIS_TASK} new run(s) — $(date) ==="
