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
# --minimal-outputs (train_head.py): grid configs are never reused after
# selection (only the winning config per fold gets retrained for
# production), so history.json/val_probs.npy/test_probs.npy are pure
# file-count overhead at 2160 runs -- only config.json/val_metrics.json
# are written, still everything scripts/select_nested_seed2.py reads.
#
# DRY_RUN=1: print every command this task would run (and which run-dir it
# resolved per fold), without running python or touching disk.
# SMOKE_ONE=1: restrict to exactly one (config, fold) run -- config 0,
# fold 0 -- for a quick end-to-end pipeline check.
#
# Run `mkdir -p outputs/logs/nested_v1/grid_heads_pbn` before submitting
# this job -- sbatch does not create missing --output/--error directories.

# SUPLAT_PERSIST_DIR/SUPLAT_REPO_ROOT overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real persist/repo roots. Default unchanged.
export SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"

set -euo pipefail
: "${SUPLAT_PERSIST_DIR:?Set SUPLAT_PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-7)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"

source "${VENV}/bin/activate"
cd "${SUPLAT_REPO_ROOT}"
mkdir -p outputs/logs/nested_v1/grid_heads_pbn

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
BYOL_SUBDIR_NAME="byol_preciseBN"

# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val. INDUCTIVE=1:
# reads from the inductive grid's own selection/byol_runs tree instead of
# outputs/grid_byol/{selection,tuningview}, and restricts FOLDS to the
# requested list (default still all 5).
if [ "${INDUCTIVE}" = "1" ]; then
    SPLITS_ROOT="${SUPLAT_PERSIST_DIR}/outputs/inductive/data_splits/2"
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/selection"
    GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/heads"
else
    SPLITS_ROOT="${SUPLAT_PERSIST_DIR}/outputs/data_splits/2"
    TUNINGVIEW_ROOT="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/tuningview"
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/selection"
    GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/heads"
fi
SEED=1
F_LABEL=1
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS <<< "${FOLDS}"

mkdir -p "${GRID_DIR}"

# ── per-fold --run-dir: that fold's v1-selected config's sw=0/f=1 backbone.
#    Reorg (2026-12-08): the 5 tuning-view backbones (one per fold -- the
#    lrstep config for folds 0/3, the lrconst/production config for folds
#    1/2/4) were consolidated into outputs/grid_byol/tuningview/fold<N>/,
#    so this is now a flat per-fold lookup -- no glob against the sweep
#    tree or PROD_BACKBONE_DIR special case needed any more (the sweep
#    tree's other 31 configs are archived; tuningview/ already holds
#    exactly the right backbone, including its data/byol_preciseBN/
#    arrays, for each fold). SELECTED is still read purely for the
#    provenance echo below. INDUCTIVE=1 never uses tuningview -- it reads
#    the grid-selected backbone's run dir DIRECTLY and deterministically
#    (the inductive grid trains with --no-timestamp, so no glob is
#    needed), per outputs/logs/inductive/00_audit.md's finding that no
#    script ever created tuningview/ in the first place. ─────────────────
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
    if [ "${INDUCTIVE}" = "1" ]; then
        FOLD_RUN_DIR[$FOLD]="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/byol_runs/${SELECTED}/data_seed_2/training_seed_2/cross_val_${FOLD}"
    else
        FOLD_RUN_DIR[$FOLD]="${TUNINGVIEW_ROOT}/fold${FOLD}"
    fi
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
            --minimal-outputs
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
