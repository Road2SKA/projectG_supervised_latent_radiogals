#!/bin/bash
#SBATCH --job-name=grid_supervised_seed1_v2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-23
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Seed-1 v2 supervised grid: lr {3e-4,1e-3,3e-3} x wd {0,1e-2,1e-1} x aug
# {off,quart_ext_nonoise} x batch {64,256} x scheduler {none,plateau} = 72
# configs, each trained at --seed {1,2,3} = 216 runs total, split evenly
# across this array's 24 tasks (3 configs x 3 seeds = 9 runs/task).
#
# --time=10:00:00, with margin for batch=64: "batch" is deliberately the
# OUTERMOST grid axis below, so each array task's 3-config slice is either
# ALL batch=64 or ALL batch=256 (72/2 = 36 configs per batch value, which
# divides evenly into 3-config task chunks: tasks 0-11 get batch=64, tasks
# 12-23 get batch=256). batch=64 means ceil(3770/64)=59 optimiser steps per
# virtual epoch vs. 15 for batch=256 -- roughly 4x more EfficientNet-B0
# forward/backward passes per virtual epoch, so batch=64 tasks run visibly
# slower than the --time=08:00:00 the all-batch=256 v1 grid
# (jobs/sbatch_grid_supervised_seed1_test.sh, 18 sequential runs) used; this
# job's per-task run count is also only half that (9 vs 18), which is the
# margin built in here.
#
# Resumable: a run is skipped if its test_metrics.json already exists (not
# val_metrics.json -- this job always passes --eval-test, so the
# completeness marker is the test-set output, same convention as
# jobs/sbatch_grid_supervised_seed1_test.sh). --overwrite is still always
# passed to train_supervised.py, protecting against a half-finished out_dir
# from a previous timed-out attempt of the same run; it never re-does an
# already-complete run because the skip check below runs first.
#
# Unlike the heads grid, NO runs here are bootstrapped from
# outputs/grids_seed1_test/ -- see scripts/reuse_seed1_runs.py's module
# docstring for why (train_supervised.py did not reproduce exactly under
# the virtual-epoch rewrite, unlike train_head.py). All 216 runs train
# from scratch.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-23)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_v2/supervised"
TRAIN_SEEDS=(1 2 3)

mkdir -p "${GRID_DIR}"

# ── grid definitions (MUST stay in sync with scripts/summarise_grid_seed1.py)
#    -- "BATCH" is the outermost loop below on purpose, see the --time
#    comment above. ───────────────────────────────────────────────────────
BATCHES=(64 256)
SCHEDULERS=("none" "plateau")
AUGS=("off" "quart_ext_nonoise")
LRS=("3e-4" "1e-3" "3e-3")
WDS=("0" "1e-2" "1e-1")

# ── enumerate all 72 (hyperparameter, not seed) combinations, in a fixed,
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

echo "=== grid_supervised_seed1_v2 — task ${SLURM_ARRAY_TASK_ID} — $(date) ==="
echo "SPLITS_DIR:     ${SPLITS_DIR}"
echo "GRID_DIR:       ${GRID_DIR}"
echo "Config range:   [${TASK_START}, ${TASK_END}) of ${N_CONFIGS_TOTAL}, x ${#TRAIN_SEEDS[@]} seeds"

N_RUN_THIS_TASK=0
for (( config_idx = TASK_START; config_idx < TASK_END; config_idx++ )); do
    NAME="${CONFIG_NAMES[$config_idx]}"
    for SEED in "${TRAIN_SEEDS[@]}"; do
        OUT_DIR="${GRID_DIR}/${NAME}/seed_${SEED}"

        if [ -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} seed=${SEED}  SKIP (test_metrics.json already exists)"
            continue
        fi

        echo "[task ${SLURM_ARRAY_TASK_ID}] ${NAME} seed=${SEED}  running ..."
        python scripts/train_supervised.py \
            --splits-dir "${SPLITS_DIR}" \
            --aug "${CONFIG_AUGS[$config_idx]}" \
            --lr "${CONFIG_LRS[$config_idx]}" \
            --wd "${CONFIG_WDS[$config_idx]}" \
            --seed "${SEED}" \
            --batch-size "${CONFIG_BATCHES[$config_idx]}" \
            --scheduler "${CONFIG_SCHEDULERS[$config_idx]}" \
            --out-dir "${OUT_DIR}" \
            --eval-test \
            --overwrite

        if [ ! -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "ERROR: ${NAME} seed=${SEED} training finished but ${OUT_DIR}/test_metrics.json is missing -- aborting." >&2
            exit 1
        fi
        N_RUN_THIS_TASK=$((N_RUN_THIS_TASK + 1))
    done
done

echo "=== Done — task ${SLURM_ARRAY_TASK_ID} ran ${N_RUN_THIS_TASK} new run(s) — $(date) ==="
