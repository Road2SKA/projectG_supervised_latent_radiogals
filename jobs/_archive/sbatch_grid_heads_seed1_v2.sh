#!/bin/bash
#SBATCH --job-name=grid_heads_seed1_v2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Seed-1 v2 head grid: lr {3e-4,1e-3,3e-3} x wd {0,1e-2,1e-1} x aug {off,
# quart_ext_nonoise} x batch {64,256} x scheduler {none,plateau} x input
# {encoder,projection} x head {linear,256,512-256} = 432 configs, each
# trained at --seed {1,2,3} = 1296 runs total, split evenly across this
# array's 8 tasks (54 configs x 3 seeds = 162 runs/task).
#
# --time=12:00:00: "batch" is deliberately the OUTERMOST grid axis below, so
# each array task's 54-config slice is either ALL batch=64 or ALL batch=256
# (432/2 = 216 configs per batch value, which divides evenly into 54-config
# task chunks: tasks 0-3 get batch=64, tasks 4-7 get batch=256). batch=64
# means ceil(3770/64)=59 optimiser steps per virtual epoch vs. 15 for
# batch=256 -- batch=64 tasks run noticeably slower, hence the margin.
#
# 36 of the 1296 runs (lr=1e-3, batch=256, scheduler=none, seed=1) are
# expected to already exist, courtesy of jobs/sbatch_reuse_seed1_runs.sh
# (copied straight from outputs/grids_seed1_test rather than retrained --
# see scripts/reuse_seed1_runs.py). Run that job FIRST. Those, plus any run
# that completed in a previous (timed-out) submission of this same array
# job, are skipped via the test_metrics.json check below -- so a fresh
# submission (with reuse already done, nothing else yet trained) actually
# trains 1296 - 36 = 1260 runs.
#
# Resumable: a run is skipped if its test_metrics.json already exists (not
# val_metrics.json -- this job always passes --eval-test, so the
# completeness marker is the test-set output, same convention as
# jobs/sbatch_grid_heads_seed1_test.sh). --overwrite is still always passed
# to train_head.py, protecting against a half-finished out_dir from a
# previous timed-out attempt of the same run; it never re-does an
# already-complete run because the skip check below runs first.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-7)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

RUN_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_1/training_seed_1"
SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_v2/heads"
TRAIN_SEEDS=(1 2 3)

mkdir -p "${GRID_DIR}"

# ── grid definitions (MUST stay in sync with scripts/summarise_grid_seed1.py
#    and scripts/reuse_seed1_runs.py) -- "BATCH" is the outermost loop below
#    on purpose, see the --time comment above. ──────────────────────────────
BATCHES=(64 256)
SCHEDULERS=("none" "plateau")
HIDDENS=(""    "256"  "512,256")
HIDDEN_TAGS=("lin" "h256" "h512-256")
INPUTS=("encoder" "projection")
AUGS=("off" "quart_ext_nonoise")
LRS=("3e-4" "1e-3" "3e-3")
WDS=("0" "1e-2" "1e-1")

# ── enumerate all 432 (hyperparameter, not seed) combinations, in a fixed,
#    deterministic order every array task re-derives identically -- this is
#    what each task slices its 54-config chunk out of, with no shared state
#    or file needed between tasks. ──────────────────────────────────────────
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

echo "=== grid_heads_seed1_v2 — task ${SLURM_ARRAY_TASK_ID} — $(date) ==="
echo "RUN_DIR:        ${RUN_DIR}"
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
        python scripts/train_head.py \
            --run-dir "${RUN_DIR}" \
            --splits-dir "${SPLITS_DIR}" \
            --input "${CONFIG_INPUTS[$config_idx]}" \
            --hidden "${CONFIG_HIDDENS[$config_idx]}" \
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
