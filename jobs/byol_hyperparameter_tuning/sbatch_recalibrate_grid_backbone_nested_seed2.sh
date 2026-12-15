#!/bin/bash
#SBATCH --job-name=recalibrate_grid_backbone_nested_seed2
#SBATCH --account=sk036
#SBATCH --array=0-4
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
# Precise-BN recalibration + byol_preciseBN extraction for ONE backbone per
# fold: that fold's own LI-BYOL-grid-selected ("v1-restricted") config --
# the same backbone jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh /
# sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh need. Unlike
# jobs/_archive/sbatch_recalibrate_bn_nested_v1.sh (95 backbones: 65
# _labelfix + 25 sw=0 production + 5 "tuningview" grid-selected), this job
# covers ONLY the grid-selected backbone, and resolves its run dir
# DIRECTLY by reading selection_v1_fold<i>.json and globbing/constructing
# the path under byol_runs/ -- never via the manual, unscripted
# outputs/grid_byol/tuningview/fold<N>/ consolidation (see
# outputs/logs/inductive/00_audit.md section 3c: no script ever created
# that directory; this job is the scripted replacement for the "read the
# grid-selected backbone" half of what that manual step accomplished).
#
# Per task (one fold):
#   1. scripts/recalibrate_bn.py -> byol_model_best_preciseBN.pt (never
#      overwrites byol_model_best.pt; reads the checkpoint's own
#      config['inductive'] to decide whether to rebuild the pool from
#      train/unlabelled/test_index.npy (False/absent) or read back
#      pretrain_pool_index.npy verbatim (True) -- see
#      scripts/recalibrate_bn.py's resolve_recalibration_pool()).
#   2. scripts/extract_cv_projections.py --byol-subdir-name byol_preciseBN
#      (never touches data/byol/), always including the
#      --augmentation quart_ext_nonoise --k-views 10 --aug-seed-base 1000
#      aug view -- the heads grid sweeps aug on every fold regardless of
#      what later gets selected, same as every other grid-selected
#      backbone always needed it transductively.
#
# DRY_RUN=1: print every planned command without running python or
# touching disk.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md,
#    01_pbn_provenance.md) ───────────────────────────────────────────────────
# INDUCTIVE=0 (default): reads outputs/grid_byol/selection/selection_v1_fold<i>.json,
#   resolves the run dir by globbing outputs/grid_byol/byol_runs/<selected>_*
#   (timestamped, since the transductive grid trains WITHOUT --no-timestamp)
#   -- NOT a byte-for-byte reproduction of any single origin/cross_val job
#   (the historical pipeline resolved these 5 backbones via the one-off
#   manual tuningview/ reorg, which this job deliberately does not use);
#   there is no "origin" DRY_RUN output to diff this mode against.
# INDUCTIVE=1: reads outputs/inductive/grid_byol/selection/selection_v1_fold<i>.json,
#   resolves the run dir DETERMINISTICALLY (no glob) at
#   outputs/inductive/grid_byol/byol_runs/<selected>/data_seed_2/training_seed_2
#   (the inductive grid trains WITH --no-timestamp -- see
#   sbatch_hpsweep_nested_seed2.sh), --splits-dir
#   outputs/inductive/data_splits/2. FOLDS picks which of the 5
#   SLURM_ARRAY_TASK_ID slots are real work (array index i uses
#   FOLDS_ARR[i]; i >= len(FOLDS) is a no-op skip) -- nothing in this
#   script contains a literal "cross_val_0".

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/nested_v1/preciseBN

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}

i=${SLURM_ARRAY_TASK_ID}
if [ "${i}" -ge "${N_FOLDS}" ]; then
    echo "[SKIP] task ${i}: >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
    echo "END: $(date)"
    exit 0
fi
fold="${FOLDS_ARR[$i]}"
echo "fold=${fold}"

if [ "${INDUCTIVE}" = "1" ]; then
    SCORING_DIR="outputs/inductive/grid_byol/selection"
    RUNS_ROOT="outputs/inductive/grid_byol/byol_runs"
    SPLITS_DIR="outputs/inductive/data_splits/2"
else
    SCORING_DIR="outputs/grid_byol/selection"
    RUNS_ROOT="outputs/grid_byol/byol_runs"
    SPLITS_DIR="outputs/data_splits/2"
fi

SELECTED=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${fold}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${SELECTED}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${fold}.json" >&2
    exit 1
fi
echo "selected_config=${SELECTED}"

if [ "${INDUCTIVE}" = "1" ]; then
    RUN_DIR="${RUNS_ROOT}/${SELECTED}/data_seed_2/training_seed_2"
    if [ "${DRY_RUN}" != "1" ] && [ ! -d "${RUN_DIR}" ]; then
        echo "ERROR: expected run dir not found (no --no-timestamp glob in inductive mode): ${RUN_DIR}" >&2
        exit 1
    fi
else
    RUN_DIR=$(ls -dt "${RUNS_ROOT}/${SELECTED}_"* 2>/dev/null | head -1)
    if [ -z "${RUN_DIR}" ]; then
        if [ "${DRY_RUN}" = "1" ]; then
            echo "[INFO] no run dir found matching ${RUNS_ROOT}/${SELECTED}_* -- using a placeholder path for DRY_RUN command printing"
            RUN_DIR="${RUNS_ROOT}/${SELECTED}_<timestamp>"
        else
            echo "ERROR: could not find run dir matching ${RUNS_ROOT}/${SELECTED}_*" >&2
            exit 1
        fi
    fi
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
    "${EXTRACT_DIR}/labelled_train_projections_aug-quart_ext_nonoise.npy"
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
        --augmentation quart_ext_nonoise
        --k-views 10
        --aug-seed-base 1000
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
