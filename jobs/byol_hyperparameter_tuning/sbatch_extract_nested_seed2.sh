#!/bin/bash
#SBATCH --job-name=extract_nested_seed2
#SBATCH --account=sk036
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Prerequisite for sbatch_score_nested_seed2.sh on the full 32-config grid:
# training (sbatch_hpsweep_nested_seed2.sh) only produces byol_model_best.pt
# per fold, not the labelled_train_{encodings,projections}.npy / train_index.npy
# score_nested_seed2.py actually reads -- those come from
# scripts/extract_cv_projections.py (see jobs/sbatch_extract_cv_projections.sh
# for the existing seed-2/production precedent this mirrors). At f_label=1.0
# the unlabelled pool is empty for every fold (checked: unlabelled_train_idx_f1.npy
# has 0 rows in all 5 folds), so this is bounded to ~6000 labelled + ~1500 test
# images per fold -- quick, unlike full-dataset extraction runs elsewhere.
#
# Same 32-config grid/index arithmetic as sbatch_hpsweep_nested_seed2.sh.
# pd128_qext_v1_wd1e-3_lrconst (index 6) is skipped -- it's the reused
# production backbone and already has its extraction done.
#
# DRY_RUN=1: print the extract_cv_projections.py command without running it.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- same 32-config
#   grid, --splits-dir outputs/data_splits/2, reads outputs/grid_byol/,
#   pd128_qext_v1_wd1e-3_lrconst (index 6) still skipped as the reused
#   backbone. FOLDS has no effect (--folds defaults to all 5 inside
#   extract_cv_projections.py, same as the un-touched job always did).
# INDUCTIVE=1: 16 v1-only configs x N_FOLDS folds (same config_idx/fold
#   arithmetic as sbatch_hpsweep_nested_seed2.sh so array indices line up
#   1:1 between the two jobs for the same FOLDS); no SKIP (nothing was
#   reused at training time -- see that job's own no-[REUSE] note); reads
#   the run dir DIRECTLY and deterministically
#   (outputs/inductive/grid_byol/byol_runs/<RUN_NAME>/data_seed_2/training_seed_2,
#   no glob -- that job trained with --no-timestamp); --splits-dir
#   outputs/inductive/data_splits/2 (symlinked to the same ../data_splits);
#   --folds <this task's one fold> (not all 5 -- INDUCTIVE mode never
#   extracts a fold this task doesn't own); writes under
#   outputs/inductive/grid_byol/, into data/byol/ (NOT byol_preciseBN --
#   that is written by the SEPARATE per-fold recalibration step, task 3).

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
# SUPLAT_REPO_ROOT overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real repo root. Default unchanged.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
cd "${SUPLAT_REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}

PD_TAGS=("pd128" "pd512")
AUG_VALUES=("quart_ext" "quart")
AUG_TAGS=("qext" "qsmp")
VIC_TAGS=("v0" "v1")
WD_TAGS=("wd1e-4" "wd1e-3")
LR_TAGS=("lrconst" "lrstep")

i=${SLURM_ARRAY_TASK_ID}

if [ "${INDUCTIVE}" = "1" ]; then
    N_CONFIGS=16
    config_idx=$(( i / N_FOLDS ))
    fold="${FOLDS_ARR[$(( i % N_FOLDS ))]}"
    if [ "${config_idx}" -ge "${N_CONFIGS}" ]; then
        echo "[SKIP] task ${i}: config_idx ${config_idx} >= ${N_CONFIGS} v1 configs -- not a valid task for FOLDS=${FOLDS}"
        echo "END: $(date)"
        exit 0
    fi
    pd_i=$(( config_idx / 8 ))
    aug_i=$(( (config_idx % 8) / 4 ))
    wd_i=$(( (config_idx % 4) / 2 ))
    lr_i=$(( config_idx % 2 ))
    vic_i=1
else
    pd_i=$(( i / 16 ))
    aug_i=$(( (i % 16) / 8 ))
    vic_i=$(( (i % 8) / 4 ))
    wd_i=$(( (i % 4) / 2 ))
    lr_i=$(( i % 2 ))
fi

RUN_NAME="${PD_TAGS[$pd_i]}_${AUG_TAGS[$aug_i]}_${VIC_TAGS[$vic_i]}_${WD_TAGS[$wd_i]}_${LR_TAGS[$lr_i]}"
if [ "${INDUCTIVE}" = "1" ]; then
    echo "Run: ${RUN_NAME}  fold=${fold}"
else
    echo "Run: ${RUN_NAME}"
fi

if [ "${INDUCTIVE}" = "1" ]; then
    RUNS_ROOT="outputs/inductive/grid_byol/byol_runs"
    SPLITS_DIR="outputs/inductive/data_splits/2"
    RUN_DIR="${RUNS_ROOT}/${RUN_NAME}/data_seed_2/training_seed_2"
    if [ ! -d "${RUN_DIR}" ]; then
        echo "ERROR: expected run dir not found (no --no-timestamp glob in inductive mode): ${RUN_DIR}"
        exit 1
    fi
    echo "Run dir: ${RUN_DIR}"

    CMD=(python scripts/extract_cv_projections.py
        --run-dir      "${RUN_DIR}"
        --data-dir     data/preprocessed/lotss
        --splits-dir   "${SPLITS_DIR}"
        --f-label      1.0
        --augmentation "${AUG_VALUES[$aug_i]}"
        --batch-size   512
        --workers      4
        --folds        "${fold}"
    )
    echo "[CMD] ${CMD[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
    fi
else
    if [ "${RUN_NAME}" = "pd128_qext_v1_wd1e-3_lrconst" ]; then
        echo "[SKIP] ${RUN_NAME}: reused production backbone, already extracted"
        echo "END: $(date)"
        exit 0
    fi

    RUNS_ROOT="outputs/grid_byol/byol_runs"
    RUN_DIR=$(ls -dt "${RUNS_ROOT}/${RUN_NAME}_"* 2>/dev/null | head -1)
    if [ -z "${RUN_DIR}" ]; then
        echo "ERROR: could not find run dir matching ${RUNS_ROOT}/${RUN_NAME}_*"
        exit 1
    fi
    echo "Run dir: ${RUN_DIR}"

    CMD=(python scripts/extract_cv_projections.py
        --run-dir      "${RUN_DIR}"
        --data-dir     data/preprocessed/lotss
        --splits-dir   outputs/data_splits/2
        --f-label      1.0
        --augmentation "${AUG_VALUES[$aug_i]}"
        --batch-size   512
        --workers      4
    )
    echo "[CMD] ${CMD[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
    fi
fi

echo "END: $(date)"
