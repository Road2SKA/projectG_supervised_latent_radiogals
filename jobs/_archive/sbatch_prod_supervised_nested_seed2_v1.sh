#!/bin/bash
#SBATCH --job-name=prod_supervised_nested_seed2_v1
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Production (FINAL) Supervised (full ENB0, trained directly on images) on
# the nested-CV seed-2 pipeline, all 5 folds (one fold per array task).
# Sibling of jobs/sbatch_prod_heads_nested_seed2_v1.sh, but: no BYOL
# backbone / --run-dir at all (train_supervised.py has none), so sw is not
# applicable -- one run per (task, f), matching
# jobs/sbatch_prod_supervised_seed2_v2.sh's own task list exactly.
#
# --split-mode final + --eval-test + --save-checkpoint -- see
# jobs/sbatch_prod_heads_nested_seed2_v1.sh's header for what each means;
# tests/test_production_nested_seed2_v1_never_reads_tuning_splits.py checks
# this script never references a tuning/earlystop_tuning split file.
#
# Tasks (7 = 5 fractions + 1 fri_vs_frii + 1 multilabel):
#   fractions:   f {0.05,0.1,0.25,0.5,1}, initial_pure        (5)
#   fri_vs_frii: f=1,                     fri_vs_frii          (1)
#   multilabel:  f=1,                     initial_multilabel  (1)
#
# Config: this fold's own selection_Supervised_fold<i>.json's selected
# config, re-looked-up in outputs/grid_classifiers/supervised/<name>/
# fold_<i>/config.json for the real hyperparameter values (same pattern as
# the heads job, not hard-coded here).
#
# Resumable: skipped per-run if test_metrics.json already exists --
# --overwrite is still passed to every python call, protecting only
# against a half-finished out_dir from a previous timed-out attempt of
# that exact run.
#
# DRY_RUN=1: print every command this task would run, without running
# python or touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-4)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

DRY_RUN="${DRY_RUN:-0}"
FOLD="${SLURM_ARRAY_TASK_ID}"

GRIDS_DIR="${PERSIST_DIR}/outputs/grid_classifiers"
SELECTION_DIR="${GRIDS_DIR}/selection"
SUP_GRID_DIR="${GRIDS_DIR}/supervised"
PROD_DIR="${PERSIST_DIR}/outputs/production_nested_seed2"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
SEED=1

mkdir -p "${PROD_DIR}"

# ── this fold's selected Supervised config -> its own config.json ─────────
SUP_CONFIG_VARS=$(python3 -c "
import json
with open('${SELECTION_DIR}/selection_Supervised_fold${FOLD}.json') as fh:
    name = json.load(fh)['selected_config']
with open('${SUP_GRID_DIR}/' + name + '/fold_${FOLD}/config.json') as fh:
    cfg = json.load(fh)
print(f'SUP_NAME=\"{name}\"')
print(f'SUP_AUG=\"{cfg[\"aug\"]}\"')
print(f'SUP_LR=\"{cfg[\"lr\"]}\"')
print(f'SUP_WD=\"{cfg[\"wd\"]}\"')
print(f'SUP_BATCH=\"{cfg[\"batch_size\"]}\"')
print(f'SUP_SCHEDULER=\"{cfg[\"scheduler\"]}\"')
")
eval "${SUP_CONFIG_VARS}"

echo "=== prod_supervised_nested_seed2_v1 — fold ${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"
echo "Selected Supervised config (fold ${FOLD}): ${SUP_NAME}"
echo "  aug=${SUP_AUG} lr=${SUP_LR} wd=${SUP_WD} batch=${SUP_BATCH} scheduler=${SUP_SCHEDULER}"

# ── pre-flight: verify every file this cell's train_supervised.py
#    invocation will read actually exists (--split-mode final +
#    --eval-test, always on here), so DRY_RUN surfaces a missing file
#    instead of a real run crashing partway through training. Sibling of
#    jobs/sbatch_prod_heads_nested_seed2_v1.sh's preflight_missing_files --
#    train_supervised.py has no --run-dir/backbone, --aug is a live
#    torchvision-style transform (suplat.data.augmentations.get_augmentation),
#    not a precomputed file, so only the splits-dir files apply. ───────────
preflight_missing_files() {
    local SPLITS_DIR="$1" F="$2"
    local needed=(
        "${SPLITS_DIR}/train_final_idx_f${F}.npy"
        "${SPLITS_DIR}/earlystop_final_idx_f${F}.npy"
        "${SPLITS_DIR}/test_idx.npy"
    )
    local p
    for p in "${needed[@]}"; do
        [ -f "${p}" ] || echo "${p}"
    done
}

# ── the 7 (task, f, label_set) cells -- identical to
#    jobs/sbatch_prod_supervised_seed2_v2.sh's own TASKS/FS/LABEL_SETS ────
TASKS=(); FS=(); LABEL_SETS=()
for f in 0.05 0.1 0.25 0.5 1; do
    TASKS+=("fractions"); FS+=("${f}"); LABEL_SETS+=("initial_pure")
done
TASKS+=("fri_vs_frii"); FS+=("1"); LABEL_SETS+=("fri_vs_frii")
TASKS+=("multilabel");  FS+=("1"); LABEL_SETS+=("initial_multilabel")

N=0
TOTAL=${#TASKS[@]}

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    N=$((N + 1))
    OUT_DIR="${PROD_DIR}/${TASK}/Supervised/f${F}/cross_val_${FOLD}"

    if [ -f "${OUT_DIR}/test_metrics.json" ]; then
        echo "[${N}/${TOTAL}] [${TASK}/Supervised/f${F}] SKIP (test_metrics.json already exists)"
        continue
    fi

    MISSING=$(preflight_missing_files "${SPLITS_DIR}" "${F}")
    if [ -n "${MISSING}" ]; then
        echo "[${N}/${TOTAL}] [${TASK}/Supervised/f${F}] MISSING INPUT FILE(S), skipping:"
        echo "${MISSING}" | sed 's/^/    /'
        continue
    fi

    CMD=(python scripts/train_supervised.py
        --splits-dir   "${SPLITS_DIR}"
        --label-set    "${LABEL_SET}"
        --split-mode   final
        --f            "${F}"
        --aug          "${SUP_AUG}"
        --lr           "${SUP_LR}"
        --wd           "${SUP_WD}"
        --batch-size   "${SUP_BATCH}"
        --scheduler    "${SUP_SCHEDULER}"
        --seed         "${SEED}"
        --out-dir      "${OUT_DIR}"
        --eval-test
        --save-checkpoint
        --overwrite
    )

    echo "[${N}/${TOTAL}] [${TASK}/Supervised/f${F}]"
    echo "[CMD] ${CMD[*]}"

    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
        if [ ! -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "ERROR: ${TASK}/Supervised/f${F} finished but ${OUT_DIR}/test_metrics.json is missing -- aborting." >&2
            exit 1
        fi
    fi
done

echo "=== Done — fold ${FOLD} — $(date) ==="
