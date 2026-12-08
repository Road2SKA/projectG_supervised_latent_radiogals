#!/bin/bash
#SBATCH --job-name=extract_nested_v1_lrstep_sw_aug
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --array=0-25
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Fills the aug-view gap found when jobs/sbatch_prod_heads_nested_seed2_v1.sh
# (job 5554564) FAILED on folds 0/2/3: Linear_projection (fold 0) and
# MLP2_projection (fold 3) both select aug=quart_ext_nonoise, and the
# lrstep config's sw>0 backbones under outputs/byol_runs_nested_v1/ -- unlike
# the production/lrconst config (folds 1/2/4), which already had this
# extraction done historically under outputs/byol_runs/ and whose files were
# simply copied over (verified by checksum, see the fold-0/3 sw=0.0 cells
# and all of fold 2, handled the same copy-based way) -- were NEVER trained
# at sw>0 anywhere before the nested-CV pipeline existed, so there is no old
# location to copy from. This job does the only remaining thing needed:
# extract_cv_projections.py's aug-view block (--k-views > 0), reusing each
# cell's OWN already-trained checkpoint in place (no retraining, no
# --checkpoint override -- extract_cv_projections.py auto-detects per-fold
# checkpoint mode since no shared byol_model_best.pt sits at the run-dir
# level for any --cross-val run). The plain embeddings are left untouched
# (extract_cv_projections.py skips that block whenever the clean
# *_projections.npy already exist and --force is not passed).
#
# Scope: fold in {0, 3} (the only folds whose any head group selects
# quart_ext_nonoise AND whose backbone config is lrstep) x the 13 distinct
# (sw, f) pairs actually read by those 33 (task, sw, f) production cells,
# excluding sw=0.0 (handled by the copy fix, not this job):
#   sw in {0.05, 0.1} x f in {0.05, 0.1, 0.25, 0.5, 1}   (10)
#   sw in {0.5, 1.0, 10.0} x f=1                          (3)
# = 13 x 2 folds = 26 tasks.
#
# --augmentation/--k-views/--aug-seed-base: EXACT same production flags
# already used for every other quart_ext_nonoise extraction in this
# pipeline (see jobs/sbatch_extract_seed2_aug.sh,
# jobs/byol_hyperparameter_tuning/sbatch_extract_nested_seed2_v1_aug.sh) --
# --k-views 10 reproducible views, seeded off --aug-seed-base 1000.
#
# Idempotent: skipped if the aug file already exists for that (run-dir,
# fold) -- extract_cv_projections.py's own aug-view skip check.
#
# DRY_RUN=1: print the planned extract_cv_projections.py command (and
# whether it would be skipped) without running python or touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"

NESTED_V1_ROOT="${PERSIST_DIR}/outputs/byol_runs_nested_v1/byol_runs"
SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"
BACKBONE_CONFIG="pd128_qext_v1_wd1e-3_lrstep"
AUG="quart_ext_nonoise"

# ── 13 (sw, f) pairs x 2 folds = 26 tasks ──────────────────────────────────
FOLDS=(); SWS=(); FS=()
for fold in 0 3; do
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

# "..._sw<sw>_f<f>" naming -- no trailing ".0" for integer-valued non-zero sw.
case "${SW}" in
    1.0)  SW_TAG="1" ;;
    10.0) SW_TAG="10" ;;
    *)    SW_TAG="${SW}" ;;
esac

echo "START: $(date)  TASK_ID=${i}  fold=${FOLD}  sw=${SW}  f=${F}"

RUN_DIR="${NESTED_V1_ROOT}/${BACKBONE_CONFIG}_sw${SW_TAG}_f${F}/data_seed_2/training_seed_2"
CKPT="${RUN_DIR}/cross_val_${FOLD}/byol_model_best.pt"
if [ ! -f "${CKPT}" ]; then
    echo "ERROR: checkpoint not found at ${CKPT}" >&2
    exit 1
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
