#!/bin/bash
#SBATCH --job-name=fix_nested_v1_sw0_aug_rows
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Fixes "aug rows" found 2026-12-07 in job 5555657 (fold 0 log): the
# sw=0.0/f<1 aug-file copy fix (jobs/byol_hyperparameter_tuning/
# sbatch_extract_nested_v1_lrstep_sw_aug.sh's sibling copy step, done
# earlier this session) copied the OLD lrstep hpsweep tree's SINGLE
# f=1-sized aug file (labelled_train_{encodings,projections}_aug-
# quart_ext_nonoise.npy, shape (10, ~6076, D)) into ALL FIVE fold-0/3
# sw=0.0 fraction destinations, including the f<1 ones -- but the lrstep
# tree only ever had ONE (f=1) extraction, so the f=0.05/0.1/0.25/0.5
# destinations got a WRONGLY-SIZED aug array: plain
# labelled_train_{encodings,projections}.npy there correctly has
# 304/608/1519/3038 rows (the real f-fraction pool), but the copied aug
# file has ~6076/6077 rows (the full f=1 pool).
#
# train_head.py's aug-view indexing
# (aug_scaled_views[view_choice[batch_idx], train_rows[batch_idx], :],
# scripts/train_head.py ~line 437) does NOT crash on this -- train_rows
# values (0..303 for f=0.05) are always in-bounds for a 6076-row array --
# it silently reads the WRONG rows (a completely different, much larger
# pool's embeddings) for every augmented training view, corrupting
# training. This is the cause of the observed test accuracy of 0.36-0.52
# at sw=0/f<1 for fold 0's Linear_projection (vs 0.82 at f=1) and fold 3's
# MLP2_projection.
#
# Fix: re-extract (not copy) the aug view at the CORRECT size, reusing the
# sw=0.0/f=1 checkpoint via --checkpoint (sw=0 training is f-independent,
# same precedent as sbatch_train_sw0_nested_seed2_v1.sh's own f<1
# extraction loop) with --f-label matching each destination's OWN
# fraction, --force to overwrite the wrongly-sized file. Only touches the
# 8 cells that were actually wrong: fold in {0, 3} (the only folds that
# select the lrstep config and whose own head grid needs this aug) x f in
# {0.05, 0.1, 0.25, 0.5} (f=1 was never wrong -- the copied file WAS the
# f=1 file). sw>0 is NOT in scope here (see
# sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh +
# sbatch_extract_nested_v1_labelfix_aug.sh for that, unrelated, fix).
#
# Pre-flight: verifies the f=1 checkpoint (being reused) and the
# plain (correctly-sized) labelled_train_{feat}.npy for this task's
# destination both exist before extracting; DRY_RUN reports a missing
# file instead of a real run crashing partway through.
#
# DRY_RUN=1: print the planned extract_cv_projections.py command (and the
# row-count mismatch this is about to fix) without running python or
# touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"

NESTED_V1_ROOT="${PERSIST_DIR}/outputs/byol_runs_nested_v1/byol_runs"
SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
SCORING_DIR="${PERSIST_DIR}/outputs/hyperparameter_tuning_nested_seed2/scoring"
AUG="quart_ext_nonoise"

FOLDS=(0 0 0 0 3 3 3 3)
FS=(0.05 0.1 0.25 0.5 0.05 0.1 0.25 0.5)

i=${SLURM_ARRAY_TASK_ID}
FOLD="${FOLDS[$i]}"
F="${FS[$i]}"

echo "START: $(date)  TASK_ID=${i}  fold=${FOLD}  f=${F}"

BACKBONE_CONFIG=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${FOLD}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${BACKBONE_CONFIG}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${FOLD}.json" >&2
    exit 1
fi

F1_CKPT="${NESTED_V1_ROOT}/${BACKBONE_CONFIG}_sw0.0_f1/data_seed_2/training_seed_2/cross_val_${FOLD}/byol_model_best.pt"
DEST_RUN_DIR="${NESTED_V1_ROOT}/${BACKBONE_CONFIG}_sw0.0_f${F}/data_seed_2/training_seed_2"
DEST_BYOL_DIR="${DEST_RUN_DIR}/cross_val_${FOLD}/data/byol"
PLAIN_FILE="${DEST_BYOL_DIR}/labelled_train_projections.npy"

if [ ! -f "${F1_CKPT}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${F1_CKPT}"
    [ "${DRY_RUN}" = "1" ] && { echo "END: $(date)"; exit 0; } || exit 1
fi
if [ ! -f "${PLAIN_FILE}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${PLAIN_FILE}"
    [ "${DRY_RUN}" = "1" ] && { echo "END: $(date)"; exit 0; } || exit 1
fi

AUG_PROJ="${DEST_BYOL_DIR}/labelled_train_projections_aug-${AUG}.npy"
if [ -f "${AUG_PROJ}" ]; then
    python3 -c "
import numpy as np
plain_n = np.load('${PLAIN_FILE}', mmap_mode='r').shape[0]
aug_n = np.load('${AUG_PROJ}', mmap_mode='r').shape[1]
print(f'  plain rows={plain_n}  aug rows={aug_n}  {\"MISMATCH (will fix)\" if plain_n != aug_n else \"already correct\"}')"
fi

# ── the one production head-cell OUTPUT built on the bad aug file (see
#    header) is already written (job 5555657 ran before this fix existed)
#    and must be removed so re-submitting the heads job doesn't SKIP it as
#    "test_metrics.json already exists" -- find which group, same lookup
#    jobs/sbatch_prod_heads_nested_seed2_v1.sh itself does. ─────────────────
HEADS_GRID_DIR="${PERSIST_DIR}/outputs/grids_nested_seed2/heads_v1"
GRIDS_DIR="${PERSIST_DIR}/outputs/grids_nested_seed2"
AFFECTED_GROUP=$(python3 -c "
import json
groups = ['Linear_encoder','Linear_projection','MLP1_encoder','MLP1_projection','MLP2_encoder','MLP2_projection']
for g in groups:
    with open('${GRIDS_DIR}/selection_' + g + '_fold${FOLD}.json') as fh:
        name = json.load(fh)['selected_config']
    with open('${HEADS_GRID_DIR}/' + name + '/fold_${FOLD}/config.json') as fh:
        cfg = json.load(fh)
    if cfg['aug'] == 'quart_ext_nonoise' and cfg['input'] == 'projection':
        print(g)
        break
")
if [ -n "${AFFECTED_GROUP}" ]; then
    STALE_OUT_DIR="${PERSIST_DIR}/outputs/production_nested_seed2/fractions/${AFFECTED_GROUP}/sw0.0_f${F}/cross_val_${FOLD}"
    if [ -d "${STALE_OUT_DIR}" ]; then
        echo "[CMD] rm -rf ${STALE_OUT_DIR}  (stale production output built on the bad aug file)"
        [ "${DRY_RUN}" != "1" ] && rm -rf "${STALE_OUT_DIR}"
    else
        echo "  no stale production output at ${STALE_OUT_DIR} (nothing to remove)"
    fi
fi

CMD=(python scripts/extract_cv_projections.py
    --run-dir        "${DEST_RUN_DIR}"
    --checkpoint     "${F1_CKPT}"
    --data-dir       data/preprocessed/lotss
    --splits-dir     "${SPLITS_ROOT}"
    --f-label        "${F}"
    --folds          "${FOLD}"
    --augmentation   "${AUG}"
    --k-views        10
    --aug-seed-base  1000
    --force
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
    AUG_ENC="${DEST_BYOL_DIR}/labelled_train_encodings_aug-${AUG}.npy"
    if [ ! -f "${AUG_PROJ}" ] || [ ! -f "${AUG_ENC}" ]; then
        echo "ERROR: extraction finished but ${AUG_PROJ} or ${AUG_ENC} is missing -- aborting." >&2
        exit 1
    fi
    python3 -c "
import numpy as np
plain_n = np.load('${PLAIN_FILE}', mmap_mode='r').shape[0]
aug_n = np.load('${AUG_PROJ}', mmap_mode='r').shape[1]
assert plain_n == aug_n, f'STILL MISMATCHED: plain={plain_n} aug={aug_n}'
print(f'  verified: plain rows={plain_n} == aug rows={aug_n}')
"
fi

echo "END: $(date)"
