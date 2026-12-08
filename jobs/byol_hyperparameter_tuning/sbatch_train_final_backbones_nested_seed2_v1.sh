#!/bin/bash
#SBATCH --job-name=train_final_backbones_nested_seed2_v1
#SBATCH --account=sk036
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# v1-restricted sibling of sbatch_train_final_backbones_nested_seed2.sh:
# same grid/mechanics, but reads each fold's selected config from
# scripts/hyperparameter_sweep/select_v1_nested_seed2.py's
# selection_v1_fold<i>.json (16 VICReg-ON configs only) instead of
# score_nested_seed2.py's selection_fold<i>.json (all 32 configs). VICReg is
# fixed ON as a design choice -- VICReg-off backbones collapse under
# supervision (see claude/handover-nested-cv.md item 6).
#
# Writes to its OWN output tree (OUTPUT_TREE below) so the original
# outputs/byol_runs_nested/ (selected over all 32 configs) is left
# completely untouched.
#
# Grid (13 NEW training runs per fold -- sw0_f1 and sw0_f<1 are NOT trained
# here, see below):
#   sw in {0.05, 0.1, 0.5, 1, 10} @ f=1                    (5)
#   sw in {0.05, 0.1}             @ f in {0.05,0.1,0.25,0.5} (8)
#   => 5 folds x 13 = 65 array tasks (0-64).
#
# sw=0 is NOT trained here at all, for any f: sw=0/f=1 IS the nested sweep's
# own trained backbone for that fold's v1-selected config (outputs/
# hyperparameter_tuning_nested_seed2/byol_runs/<config>_<timestamp>/ or the
# reused production path for pd128_qext_v1_wd1e-3_lrconst) -- "reuse it"
# per the task. That sw=0/f=1 backbone already exists for every one of the
# 16 v1 configs (same original 32-config sweep that score_nested_seed2.py
# scored), so no new sw=0 training is needed for the v1-restricted
# selection either. sw=0/f<1 needs no separate training either: supervision
# weight 0 means f_label never affects the loss, so sw=0 training is
# f-independent and identical to the sw=0/f=1 model (same precedent as
# jobs/sbatch_byol_cv5.sh / jobs/sbatch_extract_cv_projections.sh's
# existing sw=0.0/f<1 handling). A later extraction step reuses that
# checkpoint via extract_cv_projections.py --checkpoint, exactly like
# sbatch_extract_cv_projections.sh's tasks 12-15 -- not part of this job.
#
# Labelled set is train_sub+val, never test: train_byol.py's own
# labelled_train_idx_f{f} (computed internally from ITS OWN KFold split,
# unrelated to our make_val_split_cv.py/make_earlystop_splits_cv.py files)
# already equals train_sub_idx_f{f} u val_idx_f{f} by construction -- that
# IS how make_val_split_cv.py derived train_sub/val in the first place.
# train_byol.py's _save_or_verify_split guard makes this a hard check, not
# an assumption: every split file this run touches already exists on disk,
# so the guard reads-and-asserts equality rather than writing -- this run
# will CRASH loudly if its own freshly-computed split ever disagreed with
# the existing train_sub/val files, rather than silently training on the
# wrong data. Test images never enter the supervised ("friend") loss either
# way -- is_labelled is derived purely from the inner 80% KFold train pool,
# which excludes the outer test fold by construction.
#
# Collapse check: after training, print the final epoch's RankMe
# (effective_rank) and val_friend_loss from training_history.npy. For sw>0
# val_friend_loss is a BYOL loss computed from the outer test fold each
# epoch, but (see train_byol.py's train_fold()) it is NEVER used to pick a
# checkpoint -- best_model_state is unconditionally overwritten every
# epoch, so this is a pure logging/monitoring diagnostic, not test-set
# leakage into model selection.
#
# DRY_RUN=1: print the planned train_byol.py command (and which configs are
# being reused rather than trained) without running python or touching disk.

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
REPO_ROOT=/users/mbredber/p3_SUPLAT
PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"

SCORING_DIR="outputs/hyperparameter_tuning_nested_seed2/scoring"
OUTPUT_TREE="outputs/byol_runs_nested_v1"

# =============================================================================
# GRID: 5 folds x 13 (sw, f) pairs
# =============================================================================
SW_VALUES=("0.05" "0.1" "0.5" "1"  "10" "0.05" "0.05" "0.05" "0.05" "0.1"  "0.1"  "0.1"  "0.1")
F_VALUES=( "1"    "1"   "1"   "1"  "1"  "0.05" "0.1"  "0.25" "0.5"  "0.05" "0.1"  "0.25" "0.5")
N_SW_F=${#SW_VALUES[@]}

i=${SLURM_ARRAY_TASK_ID}
fold=$(( i / N_SW_F ))
sw_f_idx=$(( i % N_SW_F ))
SW="${SW_VALUES[$sw_f_idx]}"
F="${F_VALUES[$sw_f_idx]}"
F_STR="${F%.0}"

echo "fold=${fold}  sw=${SW}  f=${F}"

# =============================================================================
# This fold's v1-restricted selected config
# (scripts/hyperparameter_sweep/select_v1_nested_seed2.py)
# =============================================================================
SELECTED=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${fold}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${SELECTED}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${fold}.json"
    exit 1
fi
echo "selected_config=${SELECTED}"

# =============================================================================
# Parse the config tag into actual train_byol.py hyperparameters -- same
# tag vocabulary as sbatch_hpsweep_nested_seed2.sh's grid.
# =============================================================================
case "${SELECTED}" in
    pd128_*) PD=128 ;;
    pd512_*) PD=512 ;;
    *) echo "ERROR: unrecognised projection-dim tag in ${SELECTED}"; exit 1 ;;
esac
case "${SELECTED}" in
    *_qext_*) AUG=quart_ext ;;
    *_qsmp_*) AUG=quart ;;
    *) echo "ERROR: unrecognised augmentation tag in ${SELECTED}"; exit 1 ;;
esac
case "${SELECTED}" in
    *_v0_*) echo "ERROR: ${SELECTED} is VICReg-off -- selection_v1_fold${fold}.json should only ever select v1 configs"; exit 1 ;;
    *_v1_*) VIC_FLAGS=(--vicreg-var-weight 2.0 --vicreg-cov-weight 0.2 --vicreg-gamma 0.25) ;;
    *) echo "ERROR: unrecognised VICReg tag in ${SELECTED}"; exit 1 ;;
esac
case "${SELECTED}" in
    *_wd1e-4_*) WD=0.0001 ;;
    *_wd1e-3_*) WD=0.001 ;;
    *) echo "ERROR: unrecognised weight-decay tag in ${SELECTED}"; exit 1 ;;
esac
case "${SELECTED}" in
    *lrconst) LRSCHED=constant ;;
    *lrstep)  LRSCHED=step ;;
    *) echo "ERROR: unrecognised lr-schedule tag in ${SELECTED}"; exit 1 ;;
esac

RUN_NAME="${SELECTED}_sw${SW}_f${F_STR}"
echo "run_name=${RUN_NAME}"

CMD=(python scripts/train_byol.py
    --run-name            "${RUN_NAME}"
    --output-dir          "${OUTPUT_TREE}"
    --model-type          efficientnet-b0
    --projector           mlp
    --projection-dim      "${PD}"
    --augmentation        "${AUG}"
    --supervision-weight  "${SW}"
    --f-label             "${F}"
    --ema-decay           0.996
    --weighting           closest
    --batch-size          512
    --epochs              300
    --training-seed       2
    --data-seed           2
    --lr                  3e-4
    --lr-schedule         "${LRSCHED}"
    --weight-decay        "${WD}"
    --num-workers         4
    --no-timestamp
    --cross-val
    --fold                "${fold}"
    "${VIC_FLAGS[@]}"
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"

    RUN_DIR="${OUTPUT_TREE}/byol_runs/${RUN_NAME}/data_seed_2/training_seed_2"
    HIST_PATH="${RUN_DIR}/cross_val_${fold}/data/byol/training_history.npy"
    if [ -f "${HIST_PATH}" ]; then
        python3 -c "
import numpy as np
h = np.load('${HIST_PATH}', allow_pickle=True).item()
rank = h['effective_rank'][-1]
vfl = h.get('val_friend_loss', [None])[-1]
vfl_str = f'{vfl:.4f}' if vfl is not None else 'n/a'
print(f'[COLLAPSE CHECK] fold=${fold} sw=${SW} f=${F} config=${SELECTED} '
      f'final_rank={rank:.2f} final_val_friend_loss={vfl_str}')
"
    else
        echo "WARNING: ${HIST_PATH} not found, skipping collapse check"
    fi
fi

echo "END: $(date)"
