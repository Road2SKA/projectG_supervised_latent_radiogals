#!/bin/bash
#SBATCH --job-name=extract_nested_v1_lrstep_sw0_fractions
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-7
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# SECOND prerequisite for jobs/sbatch_prod_heads_nested_seed2_v1.sh's
# fractions task at sw=0.0: unlike the production config
# (pd128_qext_v1_wd1e-3_lrconst, used by folds 1/2/4), which already has
# f-matched sw=0.0 extractions under outputs/byol_runs/ (reused from the
# old, non-nested production_seed2_v2 pipeline), the lrstep config
# (pd128_qext_v1_wd1e-3_lrstep, folds 0/3's v1 selection) has ONLY ever been
# extracted at f=1 (stage 2 of the nested pipeline, sw=0 24-config sweep
# extraction). sw=0.0/f<1 needs its OWN extraction -- embeddings are
# f-specific (extract_cv_projections.py builds labelled_train_*.npy from
# labelled_train_idx_f{f}.npy, a DIFFERENT, smaller subset at f<1 -- not a
# re-filter of the f=1 array) -- but NOT retraining: sw=0.0 training is
# label-independent, so the f=1 checkpoint is reused via --checkpoint,
# exactly like jobs/sbatch_extract_seed2_aug.sh's REUSE_SW0_F1 runs do for
# the production config.
#
# Scope: fold in {0, 3} (the only folds that select lrstep) x f in
# {0.05, 0.1, 0.25, 0.5} -- 8 tasks. Output tree matches the production
# config's own sw=0.0/f<1 convention exactly, so
# jobs/sbatch_prod_heads_nested_seed2_v1.sh's resolve_backbone_dir() needs
# no changes once this has run:
#   outputs/byol_runs/pd128_qext_v1_wd1e-3_lrstep_sw0.0_f<f>/data_seed_2/
#   training_seed_2/cross_val_<fold>/data/byol/
#
# This ALSO produces train_index.npy/test_index.npy as a normal side effect
# of extract_cv_projections.py (unlike jobs/sbatch_fix_nested_v1_index_files.sh's
# copy-only fix for the sw>0 tree) -- no follow-up needed for these 8 cells.
#
# DRY_RUN=1: print the planned extract_cv_projections.py command without
# running python or touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"

SWEEP_RUNS_ROOT="outputs/hyperparameter_tuning_nested_seed2/byol_runs"
BYOL_RUNS_BASE="outputs/byol_runs"
SPLITS_ROOT="outputs/data_splits/2"
BACKBONE_CONFIG="pd128_qext_v1_wd1e-3_lrstep"

FOLDS=(0 3)
FRACTIONS=(0.05 0.1 0.25 0.5)

i=${SLURM_ARRAY_TASK_ID}
fold_idx=$(( i / ${#FRACTIONS[@]} ))
f_idx=$(( i % ${#FRACTIONS[@]} ))
FOLD="${FOLDS[$fold_idx]}"
F="${FRACTIONS[$f_idx]}"

echo "START: $(date)  TASK_ID=${i}  fold=${FOLD}  f=${F}"

SRC_BASE=$(ls -dt "${SWEEP_RUNS_ROOT}/${BACKBONE_CONFIG}_"* 2>/dev/null | head -1)
if [ -z "${SRC_BASE}" ]; then
    echo "ERROR: could not find sweep run dir matching ${SWEEP_RUNS_ROOT}/${BACKBONE_CONFIG}_*" >&2
    exit 1
fi
SRC_CHECKPOINT="${SRC_BASE}/cross_val_${FOLD}/byol_model_best.pt"
if [ ! -f "${SRC_CHECKPOINT}" ]; then
    echo "ERROR: checkpoint not found at ${SRC_CHECKPOINT}" >&2
    exit 1
fi

DEST_RUN_DIR="${BYOL_RUNS_BASE}/${BACKBONE_CONFIG}_sw0.0_f${F}/data_seed_2/training_seed_2"
DEST_BYOL_DIR="${DEST_RUN_DIR}/cross_val_${FOLD}/data/byol"

if [ -f "${DEST_BYOL_DIR}/train_index.npy" ]; then
    echo "[SKIP] fold=${FOLD} f=${F}: ${DEST_BYOL_DIR}/train_index.npy already exists"
    echo "END: $(date)"
    exit 0
fi

CMD=(python scripts/extract_cv_projections.py
    --run-dir      "${DEST_RUN_DIR}"
    --checkpoint   "${SRC_CHECKPOINT}"
    --data-dir     data/preprocessed/lotss
    --splits-dir   "${SPLITS_ROOT}"
    --f-label      "${F}"
    --folds        "${FOLD}"
)

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
    if [ ! -f "${DEST_BYOL_DIR}/train_index.npy" ]; then
        echo "ERROR: extraction finished but ${DEST_BYOL_DIR}/train_index.npy is missing -- aborting." >&2
        exit 1
    fi
fi

echo "END: $(date)"
