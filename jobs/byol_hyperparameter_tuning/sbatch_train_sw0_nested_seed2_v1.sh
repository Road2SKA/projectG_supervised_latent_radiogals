#!/bin/bash
#SBATCH --job-name=train_sw0_nested_seed2_v1
#SBATCH --account=sk036
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Retrains sw=0.0/f=1 for all 5 outer folds, each fold's OWN v1-selected
# config, into outputs/final_byol/ -- UNIFYING sw=0 into the same
# tree as the sw>0 final backbones (jobs/sbatch_train_final_backbones_nested_seed2_v1.sh),
# instead of sw=0 living scattered across outputs/byol_runs/ (production
# config, folds 1/2/4) and outputs/hyperparameter_tuning_nested_seed2/byol_runs/
# (lrstep config, folds 0/3) with inconsistent extraction coverage (only
# the production config had f<1 extractions -- "Gap B", now made
# unnecessary by this job: see sbatch_extract_nested_v1_lrstep_sw0_fractions.sh,
# NOT submitted).
#
# sw=0.0 training is fully deterministic given the same data-seed/
# training-seed/hyperparameters/fold (already proven bit-identical for the
# sw>0 case -- claude/handover-nested-cv.md's rank-comparison finding), so
# this retrain is EXPECTED to reproduce the EXACT SAME checkpoint/embeddings
# as whichever backbone outputs/grids_nested_seed2/heads_v1/ (etc.) already
# used for that fold -- this is a validation-by-redundant-computation, not
# a new training decision. The verification itself
# (scripts/compare_sw0_retrain_nested_seed2_v1.py) runs AFTER this job
# finishes, separately -- not part of this job.
#
# After training, extracts embeddings for f in {0.05, 0.1, 0.25, 0.5}
# (genuinely different labelled-subset embeddings, reusing the
# JUST-TRAINED checkpoint via --checkpoint, no retraining) into sibling
# run dirs <config>_sw0.0_f<f>/ -- same convention as the already-existing
# production-config f<1 extractions under outputs/byol_runs/. f=1 itself
# needs no separate extraction call: train_byol.py's own end-of-training
# embeddings dump already covers it (see train_byol.py's EXTRACT
# PROJECTIONS/ENCODINGS section) -- this job only adds the missing
# train_index.npy/test_index.npy there via a cheap copy (same technique as
# jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh;
# proven order-preserving by that job's own header comment), not a second
# GPU forward pass over data already encoded once.
#
# DRY_RUN=1: print every planned command without running python or
# touching disk.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md,
#    01_pbn_provenance.md) ───────────────────────────────────────────────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- array index IS
#   the fold number directly (0-4), reads outputs/grid_byol/selection,
#   writes outputs/final_byol, f<1 FRACTIONS extraction loop runs as before.
# INDUCTIVE=1: array index i maps to fold=FOLDS_ARR[i] (i >= len(FOLDS) is
#   a no-op skip); reads outputs/inductive/grid_byol/selection;
#   --pool-exclude-name earlystop_final_idx_f1.npy and --inductive
#   --no-precise-bn added to the training command (--no-timestamp/
#   --cross-val/--fold/--training-seed/--data-seed were ALREADY present,
#   unchanged); writes outputs/inductive/final_byol. The f<1 FRACTIONS
#   extraction loop is SKIPPED entirely in this mode -- out of scope for
#   the inductive f=1 fold-0 chain the audit covers; f=1's own embeddings
#   (train_byol.py's own end-of-training dump) and the train_index.npy/
#   test_index.npy copy step below are unaffected and still run.
#
# ── SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
#    seed_noise/) ────────────────────────────────────────────────────────────
# SEEDS (default "2", the single hardcoded training-seed this script always
#   used before): space-separated --training-seed list. WHENEVER this
#   script is already in its FOLDS-array mode (INDUCTIVE=1 or
#   SEED_NOISE_ROOT set), the array task id decomposes as
#   seed_idx = i % N_SEEDS, fold_pos = i / N_SEEDS; with the default
#   SEEDS="2" (N_SEEDS=1) this is arithmetically identical to the
#   pre-existing fold_pos=i mapping, so plain INDUCTIVE=1 behavior is
#   unaffected. The INDUCTIVE=0/SEED_NOISE_ROOT-unset branch (array index
#   IS the fold, 0-4) is untouched by SEEDS entirely -- always trains at
#   TRAINING_SEED=SEEDS_ARR[0] ("2" by default).
# SEED_NOISE_ROOT (default unset): overrides OUTPUT_TREE to
#   "${SEED_NOISE_ROOT}/final_byol" (SCORING_DIR/SPLITS_ROOT stay the fixed/
#   shared originals -- never duplicated under the new root) and ALSO
#   suppresses the f<1 FRACTIONS extraction loop (same rationale as
#   INDUCTIVE=1: seed-noise scope is f=1 only). Unset: OUTPUT_TREE, the
#   task-id decomposition, and the FRACTIONS loop are EXACTLY as before --
#   every DRY_RUN command this script prints is byte-identical to
#   pre-seed-noise behavior (tests/test_seed_noise_jobs_dry_run.py).

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real repo/persist roots. Default unchanged.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"
cd "${SUPLAT_REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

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
    SPLITS_ROOT="outputs/inductive/data_splits/2"
else
    SCORING_DIR="outputs/grid_byol/selection"
    OUTPUT_TREE="outputs/final_byol"
    SPLITS_ROOT="outputs/data_splits/2"
fi
if [ -n "${SEED_NOISE_ROOT}" ]; then
    OUTPUT_TREE="${SEED_NOISE_ROOT}/final_byol"
fi
FRACTIONS=("0.05" "0.1" "0.25" "0.5")

if [ "${INDUCTIVE}" = "1" ] || [ -n "${SEED_NOISE_ROOT}" ]; then
    i=${SLURM_ARRAY_TASK_ID}
    seed_idx=$(( i % N_SEEDS ))
    fold_pos=$(( i / N_SEEDS ))
    if [ "${fold_pos}" -ge "${N_FOLDS}" ]; then
        echo "[SKIP] task ${i}: >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
        echo "END: $(date)"
        exit 0
    fi
    fold="${FOLDS_ARR[$fold_pos]}"
    TRAINING_SEED="${SEEDS_ARR[$seed_idx]}"
else
    fold=${SLURM_ARRAY_TASK_ID}
    TRAINING_SEED="${SEEDS_ARR[0]}"
fi
echo "fold=${fold}  sw=0.0  f=1"
[ -n "${SEED_NOISE_ROOT}" ] && echo "training_seed=${TRAINING_SEED}"

# ── This fold's v1-restricted selected config (same resolution as
#    sbatch_train_final_backbones_nested_seed2_v1.sh) ──────────────────────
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

RUN_NAME="${SELECTED}_sw0.0_f1"
echo "run_name=${RUN_NAME}"

TRAIN_CMD=(python scripts/train_byol.py
    --run-name            "${RUN_NAME}"
    --output-dir          "${OUTPUT_TREE}"
    --model-type          efficientnet-b0
    --projector           mlp
    --projection-dim      "${PD}"
    --augmentation        "${AUG}"
    --supervision-weight  0.0
    --f-label             1
    --ema-decay           0.996
    --weighting           closest
    --batch-size          512
    --epochs              300
    --training-seed       "${TRAINING_SEED}"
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
if [ "${INDUCTIVE}" = "1" ]; then
    TRAIN_CMD+=(--inductive --no-precise-bn --pool-exclude-name earlystop_final_idx_f1.npy)
fi

echo "[CMD] ${TRAIN_CMD[*]}"

RUN_DIR="${OUTPUT_TREE}/byol_runs/${RUN_NAME}/data_seed_2/training_seed_${TRAINING_SEED}"
FOLD_DIR="${RUN_DIR}/cross_val_${fold}"
BYOL_DIR="${FOLD_DIR}/data/byol"

if [ "${DRY_RUN}" != "1" ]; then
    "${TRAIN_CMD[@]}"
    if [ ! -f "${FOLD_DIR}/byol_model_best.pt" ]; then
        echo "ERROR: training finished but ${FOLD_DIR}/byol_model_best.pt is missing -- aborting." >&2
        exit 1
    fi
fi

# ── f=1: copy the missing index files (training already wrote the
#    embeddings themselves, in the same row order -- see header comment). ──
LAB_SRC="${SPLITS_ROOT}/cross_val_${fold}/labelled_train_idx_f1.npy"
TEST_SRC="${SPLITS_ROOT}/cross_val_${fold}/test_idx.npy"
echo "[CMD] cp ${LAB_SRC} ${BYOL_DIR}/train_index.npy"
echo "[CMD] cp ${TEST_SRC} ${BYOL_DIR}/test_index.npy"
if [ "${DRY_RUN}" != "1" ]; then
    cp "${LAB_SRC}" "${BYOL_DIR}/train_index.npy"
    cp "${TEST_SRC}" "${BYOL_DIR}/test_index.npy"
fi

# ── f<1: real extraction, reusing the just-trained checkpoint -- SKIPPED
#    entirely in inductive mode or seed-noise mode (see header comment). ───
if [ "${INDUCTIVE}" != "1" ] && [ -z "${SEED_NOISE_ROOT}" ]; then
    CHECKPOINT="${FOLD_DIR}/byol_model_best.pt"
    for F in "${FRACTIONS[@]}"; do
        DEST_RUN_DIR="${OUTPUT_TREE}/byol_runs/${SELECTED}_sw0.0_f${F}/data_seed_2/training_seed_${TRAINING_SEED}"
        DEST_BYOL_DIR="${DEST_RUN_DIR}/cross_val_${fold}/data/byol"

        if [ -f "${DEST_BYOL_DIR}/train_index.npy" ]; then
            echo "[SKIP] fold=${fold} f=${F}: ${DEST_BYOL_DIR}/train_index.npy already exists"
            continue
        fi

        EXTRACT_CMD=(python scripts/extract_cv_projections.py
            --run-dir      "${DEST_RUN_DIR}"
            --checkpoint   "${CHECKPOINT}"
            --data-dir     data/preprocessed/lotss
            --splits-dir   "${SPLITS_ROOT}"
            --f-label      "${F}"
            --folds        "${fold}"
        )
        echo "[CMD] ${EXTRACT_CMD[*]}"
        if [ "${DRY_RUN}" != "1" ]; then
            "${EXTRACT_CMD[@]}"
            if [ ! -f "${DEST_BYOL_DIR}/train_index.npy" ]; then
                echo "ERROR: extraction finished but ${DEST_BYOL_DIR}/train_index.npy is missing -- aborting." >&2
                exit 1
            fi
        fi
    done
fi

echo "END: $(date)"
