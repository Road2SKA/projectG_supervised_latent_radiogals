#!/bin/bash
#SBATCH --job-name=recalibrate_final_backbones_nested_seed2
#SBATCH --account=sk036
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/preciseBN/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/preciseBN/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# NOTE (CLAUDE.md "SLURM log placement"): sbatch does NOT create missing
# --output/--error directories. Run `mkdir -p outputs/logs/nested_v1/preciseBN`
# before submitting this job.
#
# Precise-BN recalibration + byol_preciseBN extraction for the TWO final
# backbones per fold this chain needs: w_sup=0.1/f=1 (_labelfix) and
# w_sup=0.0/f=1, produced by
# sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh and
# sbatch_train_sw0_nested_seed2_v1.sh respectively. Unlike
# jobs/_archive/sbatch_recalibrate_bn_nested_v1.sh (95 backbones across
# the full transductive production grid), this job covers ONLY these 2 x
# N_FOLDS backbones, and resolves each run dir DETERMINISTICALLY (both
# final-backbone jobs train with --no-timestamp, so RUN_DIR is a plain
# string join, no glob needed and no "tuningview"-style manual
# consolidation involved).
#
# Per task (one (fold, backbone) pair):
#   1. scripts/recalibrate_bn.py -> byol_model_best_preciseBN.pt (never
#      overwrites byol_model_best.pt; reads the checkpoint's own
#      config['inductive'] to decide whether to rebuild the pool from
#      train/unlabelled/test_index.npy (False/absent) or read back
#      pretrain_pool_index.npy verbatim (True)).
#   2. scripts/extract_cv_projections.py --byol-subdir-name byol_preciseBN
#      (never touches data/byol/).
#
# Array: 2 backbones x N_FOLDS folds (task i: backbone_idx = i % 2,
# fold_pos = i / 2, fold = FOLDS_ARR[fold_pos]). backbone_idx 0 =
# sw0.1_f1_labelfix, 1 = sw0.0_f1.
#
# DRY_RUN=1: print every planned command without running python or
# touching disk.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md,
#    01_pbn_provenance.md) ───────────────────────────────────────────────────
# INDUCTIVE=0 (default): reads outputs/grid_byol/selection/selection_v1_fold<i>.json,
#   outputs/final_byol/byol_runs/. NOT a byte-for-byte reproduction of any
#   single origin/cross_val job (the historical pipeline recalibrated
#   these same backbones as 2 of the 95 entries in
#   sbatch_recalibrate_bn_nested_v1.sh's combined array); there is no
#   "origin" DRY_RUN output to diff this mode against.
# INDUCTIVE=1: reads outputs/inductive/grid_byol/selection/selection_v1_fold<i>.json,
#   outputs/inductive/final_byol/byol_runs/. FOLDS picks which fold-slots
#   are real work. Nothing in this script contains a literal "cross_val_0".
#
# ── SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
#    seed_noise/) ────────────────────────────────────────────────────────────
# SEEDS (default "2", the single hardcoded training-seed this script always
#   used before): space-separated --training-seed list this backbone was
#   trained at (jobs/byol_hyperparameter_tuning/
#   sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh /
#   sbatch_train_sw0_nested_seed2_v1.sh). Task id now decomposes 3-way:
#   backbone_idx = i % 2, rem = i / 2, seed_idx = rem % N_SEEDS,
#   fold_pos = rem / N_SEEDS. With the default SEEDS="2" (N_SEEDS=1) this
#   is arithmetically identical to the pre-existing backbone_idx/fold_pos
#   mapping (rem IS fold_pos), so default behavior is unaffected.
# SEED_NOISE_ROOT (default unset): overrides OUTPUT_TREE to
#   "${SEED_NOISE_ROOT}/final_byol" (SCORING_DIR/SPLITS_DIR stay the fixed/
#   shared originals). Unset: OUTPUT_TREE and the task-id decomposition are
#   EXACTLY as before -- every DRY_RUN command byte-identical to
#   pre-seed-noise behavior (tests/test_seed_noise_jobs_dry_run.py).

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real repo/persist roots. Default unchanged.
# (This script previously hardcoded REPO_ROOT and exported the legacy,
# non-SUPLAT-prefixed PERSIST_DIR directly -- the exact ambient-collision
# pattern tests/test_inductive_jobs_dry_run.py's test_legacy_generic_env_
# names_are_ignored guards every sibling script against; PERSIST_DIR itself
# was never actually read anywhere else in this file, so this rename is a
# pure no-op at the default value.)
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"
cd "${SUPLAT_REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/nested_v1/preciseBN

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}
SEEDS="${SEEDS:-2}"
read -ra SEEDS_ARR <<< "${SEEDS}"
N_SEEDS=${#SEEDS_ARR[@]}
SEED_NOISE_ROOT="${SEED_NOISE_ROOT:-}"

if [ "${INDUCTIVE}" = "1" ]; then
    SCORING_DIR="outputs/inductive/grid_byol/selection"
    OUTPUT_TREE="outputs/inductive/final_byol"
    SPLITS_DIR="outputs/inductive/data_splits/2"
else
    SCORING_DIR="outputs/grid_byol/selection"
    OUTPUT_TREE="outputs/final_byol"
    SPLITS_DIR="outputs/data_splits/2"
fi
if [ -n "${SEED_NOISE_ROOT}" ]; then
    OUTPUT_TREE="${SEED_NOISE_ROOT}/final_byol"
fi

i=${SLURM_ARRAY_TASK_ID}
backbone_idx=$(( i % 2 ))
rem=$(( i / 2 ))
seed_idx=$(( rem % N_SEEDS ))
fold_pos=$(( rem / N_SEEDS ))
if [ "${fold_pos}" -ge "${N_FOLDS}" ]; then
    echo "[SKIP] task ${i}: fold_pos ${fold_pos} >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
    echo "END: $(date)"
    exit 0
fi
fold="${FOLDS_ARR[$fold_pos]}"
TRAINING_SEED="${SEEDS_ARR[$seed_idx]}"

SELECTED=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${fold}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${SELECTED}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${fold}.json" >&2
    exit 1
fi

if [ "${backbone_idx}" = "0" ]; then
    RUN_NAME="${SELECTED}_sw0.1_f1_labelfix"
else
    RUN_NAME="${SELECTED}_sw0.0_f1"
fi
echo "fold=${fold}  selected_config=${SELECTED}  run_name=${RUN_NAME}"
[ -n "${SEED_NOISE_ROOT}" ] && echo "training_seed=${TRAINING_SEED}"

RUN_DIR="${OUTPUT_TREE}/byol_runs/${RUN_NAME}/data_seed_2/training_seed_${TRAINING_SEED}"
if [ "${DRY_RUN}" != "1" ] && [ ! -d "${RUN_DIR}" ]; then
    echo "ERROR: expected run dir not found: ${RUN_DIR}" >&2
    exit 1
fi
echo "run_dir=${RUN_DIR}"

FOLD_DIR="${RUN_DIR}/cross_val_${fold}"
PRECISE_CKPT="${FOLD_DIR}/byol_model_best_preciseBN.pt"

# ── 1. recalibrate ──────────────────────────────────────────────────────
if [ -f "${PRECISE_CKPT}" ]; then
    echo "[SKIP recalibrate] ${PRECISE_CKPT} already exists"
else
    CMD_RECAL=(python scripts/recalibrate_bn.py
        --run-dir "${RUN_DIR}"
        --fold "${fold}"
        --data-dir data/preprocessed/lotss
    )
    echo "[CMD] ${CMD_RECAL[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD_RECAL[@]}"
        [ -f "${PRECISE_CKPT}" ] || { echo "ERROR: ${PRECISE_CKPT} missing after recalibrate_bn.py" >&2; exit 1; }
    fi
fi

# ── 2. re-extract into data/byol_preciseBN/ ─────────────────────────────
EXTRACT_DIR="${FOLD_DIR}/data/byol_preciseBN"
EXPECTED_EXTRACT_FILES=(
    "${EXTRACT_DIR}/train_index.npy"
    "${EXTRACT_DIR}/labelled_train_projections.npy"
    "${EXTRACT_DIR}/labelled_train_encodings.npy"
    "${EXTRACT_DIR}/test_projections.npy"
    "${EXTRACT_DIR}/test_encodings.npy"
    "${EXTRACT_DIR}/test_index.npy"
)

EXTRACTION_COMPLETE=1
for _f in "${EXPECTED_EXTRACT_FILES[@]}"; do
    if [ ! -f "${_f}" ]; then
        EXTRACTION_COMPLETE=0
        break
    fi
done

if [ "${EXTRACTION_COMPLETE}" = "1" ]; then
    echo "[SKIP extract] all ${#EXPECTED_EXTRACT_FILES[@]} expected file(s) already exist under ${EXTRACT_DIR}"
else
    CMD_EXTRACT=(python scripts/extract_cv_projections.py
        --run-dir "${RUN_DIR}"
        --checkpoint "${PRECISE_CKPT}"
        --data-dir data/preprocessed/lotss
        --splits-dir "${SPLITS_DIR}"
        --f-label 1.0
        --folds "${fold}"
        --byol-subdir-name byol_preciseBN
    )
    echo "[CMD] ${CMD_EXTRACT[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD_EXTRACT[@]}"
        for _f in "${EXPECTED_EXTRACT_FILES[@]}"; do
            [ -f "${_f}" ] || { echo "ERROR: ${_f} missing after extract_cv_projections.py" >&2; exit 1; }
        done
    fi
fi

echo "END: $(date)"
