#!/bin/bash
#SBATCH --job-name=extract_nested_v1_labelfix_aug
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-38
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Re-extracts the quart_ext_nonoise aug views on the CORRECTED
# (--labelled-pool-restrict-file) backbones from
# sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh. The OLD aug
# files for these (fold, sw, f) cells (whether fresh-extracted by
# sbatch_extract_nested_v1_lrstep_sw_aug.sh, or copied from the old lrconst
# tree) were computed from the now-invalid, early-stop-contaminated
# checkpoints -- a different model -- so they must be redone from scratch
# against the _labelfix checkpoints, not reused.
#
# Scope: every (fold, sw, f) pair, across ALL 5 folds' own v1-selected
# config, where at least one head group selects aug=quart_ext_nonoise AND
# sw>0 (sw=0 is unaffected by the contamination, its aug files stay valid
# -- see sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh's own
# header for why). One extraction call per (fold, sw, f) produces BOTH the
# _encodings and _projections aug files in a single pass (see
# scripts/extract_cv_projections.py's own module docstring) regardless of
# which input(s) actually need it, so this is 39 tasks (13 (sw,f) pairs x
# the 3 folds -- 0, 2, 3 -- that have any affected group; folds 1/4 need
# none), not 52 (fold,sw,f,input) cells.
#
# Does NOT depend on the Gap-A index-file fix
# (sbatch_fix_nested_v1_index_files.sh) having run first: like the clean
# embeddings, the aug-view block independently re-derives the labelled
# subset from --splits-dir/--f-label each time (see
# scripts/extract_cv_projections.py), it never reads train_index.npy.
# Both this job and that fix only need
# sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh to have
# finished -- run in either order.
#
# Pre-flight: verifies the _labelfix checkpoint exists for this task's
# (fold, sw, f) before extracting; DRY_RUN reports a missing file instead
# of a real run crashing partway through.
#
# --augmentation/--k-views/--aug-seed-base: EXACT same production flags as
# every other quart_ext_nonoise extraction in this pipeline.
#
# Idempotent: skipped if the aug file already exists for that (run-dir,
# fold) -- extract_cv_projections.py's own aug-view skip check.
#
# DRY_RUN=1: print the planned extract_cv_projections.py command (and
# whether it would be skipped, or which checkpoint is missing) without
# running python or touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"

NESTED_V1_ROOT="${PERSIST_DIR}/outputs/byol_runs_nested_v1/byol_runs"
SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
SCORING_DIR="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/scoring"
AUG="quart_ext_nonoise"

# ── 13 (sw, f) pairs x 3 folds (0, 2, 3 -- the only folds with any
#    quart_ext_nonoise-selecting group) = 39 tasks ─────────────────────────
FOLDS_WITH_AUG=(0 2 3)
FOLDS=(); SWS=(); FS=()
for fold in "${FOLDS_WITH_AUG[@]}"; do
    for sw in 0.05 0.1; do
        for f in 0.05 0.1 0.25 0.5 1; do
            FOLDS+=("${fold}"); SWS+=("${sw}"); FS+=("${f}")
        done
    done
    for sw in 0.5 1.0 10.0; do
        FOLDS+=("${fold}"); SWS+=("${sw}"); FS+=("1")
    done
done

i=${SLURM_ARRAY_TASK_ID}
FOLD="${FOLDS[$i]}"
SW="${SWS[$i]}"
F="${FS[$i]}"

case "${SW}" in
    1.0)  SW_TAG="1" ;;
    10.0) SW_TAG="10" ;;
    *)    SW_TAG="${SW}" ;;
esac

echo "START: $(date)  TASK_ID=${i}  fold=${FOLD}  sw=${SW}  f=${F}"

BACKBONE_CONFIG=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${FOLD}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${BACKBONE_CONFIG}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${FOLD}.json" >&2
    exit 1
fi

RUN_DIR="${NESTED_V1_ROOT}/${BACKBONE_CONFIG}_sw${SW_TAG}_f${F}_labelfix/data_seed_2/training_seed_2"
CKPT="${RUN_DIR}/cross_val_${FOLD}/byol_model_best.pt"
if [ ! -f "${CKPT}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${CKPT}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "END: $(date)"
        exit 0
    else
        exit 1
    fi
fi

AUG_PROJ="${RUN_DIR}/cross_val_${FOLD}/data/byol/labelled_train_projections_aug-${AUG}.npy"
AUG_ENC="${RUN_DIR}/cross_val_${FOLD}/data/byol/labelled_train_encodings_aug-${AUG}.npy"
if [ -f "${AUG_PROJ}" ] && [ -f "${AUG_ENC}" ]; then
    echo "[SKIP] fold=${FOLD} sw=${SW} f=${F}: ${AUG_PROJ} already exists"
    echo "END: $(date)"
    exit 0
fi

CMD=(python scripts/extract_cv_projections.py
    --run-dir        "${RUN_DIR}"
    --data-dir       data/preprocessed/lotss
    --splits-dir     "${SPLITS_ROOT}"
    --f-label        "${F}"
    --folds          "${FOLD}"
    --augmentation   "${AUG}"
    --k-views        10
    --aug-seed-base  1000
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
    if [ ! -f "${AUG_PROJ}" ] || [ ! -f "${AUG_ENC}" ]; then
        echo "ERROR: extraction finished but ${AUG_PROJ} or ${AUG_ENC} is missing -- aborting." >&2
        exit 1
    fi
fi

echo "END: $(date)"
