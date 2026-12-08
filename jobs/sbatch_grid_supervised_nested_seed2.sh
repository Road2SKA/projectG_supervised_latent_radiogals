#!/bin/bash
#SBATCH --job-name=grid_supervised_nested_seed2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-23
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=18:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Nested-CV seed-2 TUNING supervised grid: same 72-config hyperparameter
# grid as jobs/sbatch_grid_supervised_seed1_v2.sh (batch {64,256} x
# scheduler {none,plateau} x aug {off,quart_ext_nonoise} x lr
# {3e-4,1e-3,3e-3} x wd {0,1e-2,1e-1}), each trained at --split-mode tuning
# --f 1 across all 5 outer seed-2 folds instead of 3 training seeds -- head
# weight-init seed is fixed at 1 throughout (the thing varying per run is
# the FOLD's own train_tuning/earlystop_tuning/val split, not a different
# init seed). 72 configs x 5 folds = 360 runs total, split across this
# array's 24 tasks (3 configs x 5 folds = 15 runs/task).
#
# --split-mode tuning trains on train_tuning_idx_f1, early-stops on
# earlystop_tuning_idx_f1, and reports the selection macro F1 on val_idx_f1
# -- see scripts/train_supervised.py's --split-mode help. --eval-test is
# NEVER passed: this is a hyperparameter-tuning grid, and --split-mode
# tuning refuses --eval-test outright at the code level anyway (test data
# must never influence which config gets selected).
#
# Resumable: a run is skipped if its val_metrics.json already exists (the
# only output file --split-mode tuning without --eval-test ever produces
# that marks genuine completion) -- same convention as
# jobs/sbatch_grid_supervised_seed1.sh. --overwrite is still always passed,
# protecting only against a half-finished out_dir from a previous
# timed-out attempt of that SAME (config, fold).
#
# DRY_RUN=1: print every command this task would run, without running
# python or touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-23)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

DRY_RUN="${DRY_RUN:-0}"

SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
GRID_DIR="${PERSIST_DIR}/outputs/grids_nested_seed2/supervised"
SEED=1
F_LABEL=1
FOLDS=(0 1 2 3 4)

mkdir -p "${GRID_DIR}"

# ── grid definitions (MUST stay in sync with jobs/sbatch_grid_supervised_seed1_v2.sh
#    / scripts/summarise_grid_seed1.py) -- "BATCH" outermost for the same
#    time-margin reason as that script (batch=64 configs run ~4x slower
#    per virtual epoch than batch=256). ──────────────────────────────────────
BATCHES=(64 256)
SCHEDULERS=("none" "plateau")
AUGS=("off" "quart_ext_nonoise")
LRS=("3e-4" "1e-3" "3e-3")
WDS=("0" "1e-2" "1e-1")

# ── enumerate all 72 (hyperparameter, not fold) combinations, in a fixed,
#    deterministic order every array task re-derives identically. ──────────
CONFIG_NAMES=()
CONFIG_AUGS=()
CONFIG_LRS=()
CONFIG_WDS=()
CONFIG_BATCHES=()
CONFIG_SCHEDULERS=()
for BATCH in "${BATCHES[@]}"; do
    for SCHEDULER in "${SCHEDULERS[@]}"; do
        for AUG in "${AUGS[@]}"; do
            for LR in "${LRS[@]}"; do
                for WD in "${WDS[@]}"; do
                    CONFIG_NAMES+=("${AUG}_lr${LR}_wd${WD}_bs${BATCH}_sch${SCHEDULER}")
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

N_CONFIGS_TOTAL=${#CONFIG_NAMES[@]}
N_ARRAY_TASKS=24
if [ "${N_CONFIGS_TOTAL}" -ne 72 ]; then
    echo "ERROR: built ${N_CONFIGS_TOTAL} configs, expected 72 -- aborting." >&2
    exit 1
fi
if [ $(( N_CONFIGS_TOTAL % N_ARRAY_TASKS )) -ne 0 ]; then
    echo "ERROR: ${N_CONFIGS_TOTAL} configs does not divide evenly into ${N_ARRAY_TASKS} array tasks." >&2
    exit 1
fi
CONFIGS_PER_TASK=$(( N_CONFIGS_TOTAL / N_ARRAY_TASKS ))   # 3
TASK_START=$(( SLURM_ARRAY_TASK_ID * CONFIGS_PER_TASK ))
TASK_END=$(( TASK_START + CONFIGS_PER_TASK ))             # exclusive

# SMOKE_ONE=1: restrict to exactly one (config, fold) run -- config 0
# (first in CONFIG_NAMES), fold 0 -- regardless of which array index this
# was submitted as. For a quick end-to-end pipeline check before launching
# the full 360-run grid.
if [ "${SMOKE_ONE:-0}" = "1" ]; then
    TASK_START=0
    TASK_END=1
    FOLDS=(0)
    echo "SMOKE_ONE=1: restricting to config 0 (${CONFIG_NAMES[0]}), fold 0 only"
fi

echo "=== grid_supervised_nested_seed2 — task ${SLURM_ARRAY_TASK_ID} — $(date) ==="
echo "SPLITS_ROOT:    ${SPLITS_ROOT}"
echo "GRID_DIR:       ${GRID_DIR}"
echo "Config range:   [${TASK_START}, ${TASK_END}) of ${N_CONFIGS_TOTAL}, x ${#FOLDS[@]} folds"

N_RUN_THIS_TASK=0
for (( config_idx = TASK_START; config_idx < TASK_END; config_idx++ )); do
    NAME="${CONFIG_NAMES[$config_idx]}"
    for FOLD in "${FOLDS[@]}"; do
        SPLITS_DIR="${SPLITS_ROOT}/cross_val_${FOLD}"
        OUT_DIR="${GRID_DIR}/${NAME}/fold_${FOLD}"

        if [ -f "${OUT_DIR}/val_metrics.json" ]; then
            echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} fold=${FOLD}  SKIP (val_metrics.json already exists)"
            continue
        fi

        CMD=(python scripts/train_supervised.py
            --splits-dir   "${SPLITS_DIR}"
            --aug          "${CONFIG_AUGS[$config_idx]}"
            --lr           "${CONFIG_LRS[$config_idx]}"
            --wd           "${CONFIG_WDS[$config_idx]}"
            --seed         "${SEED}"
            --batch-size   "${CONFIG_BATCHES[$config_idx]}"
            --scheduler    "${CONFIG_SCHEDULERS[$config_idx]}"
            --split-mode   tuning
            --f            "${F_LABEL}"
            --out-dir      "${OUT_DIR}"
            --overwrite
        )

        echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} fold=${FOLD}"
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
