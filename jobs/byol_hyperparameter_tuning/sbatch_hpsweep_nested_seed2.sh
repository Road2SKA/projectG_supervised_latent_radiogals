#!/bin/bash
#SBATCH --job-name=byol_hpsweep_nested_seed2
#SBATCH --account=sk036
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Outer-fold BYOL hyperparameter sweep for the nested-CV scheme: same 2^5=32
# config grid as sbatch_hpsweep.sh, but trained per seed-2 outer fold
# (--cross-val --data-seed 2 --training-seed 2) at sw=0 instead of the
# seed-1 single 70/30 split. --cross-val makes train_byol.py train all 5
# folds internally in one process (CV_N_FOLDS=5), so each of the 32 array
# tasks below covers 5 folds -> 160 fold-trainings total across the sweep.
#
# Path note: --output-dir is "outputs/<name>", so SPLITS_DIR inside
# train_byol.py resolves to OUTPUT_BASE.parent/data_splits/<seed> =
# outputs/data_splits/2 — the SAME directory (via the outputs/ symlink to
# $PERSIST_DIR/outputs) that already holds the seed-2 outer-fold splits and
# the inner val splits made by sbatch_make_val_split_seed2.sh. This is
# intentional: every seed-2 sweep must share the same 5 outer folds. Each
# task unconditionally re-saves train_idx.npy/test_idx.npy/
# labelled_train_idx_f1.npy/unlabelled_train_idx_f1.npy per fold (train_byol.py
# has no exists-check there), but KFold(shuffle=True, random_state=2) over
# the same fixed images array is deterministic, so the content is a no-op
# overwrite. It never writes val_idx_f*.npy/train_sub_idx_f*.npy (different
# filenames, owned by make_val_split_cv.py) — those are not touched.
# Caveat: with --array=0-31 up to 32 tasks hit these same ~20 shared files
# at once (an unguarded write race); harmless in content but not literally
# safe I/O. If you want this fully serialized, run array index 6 (the
# reused config, see below) or any single config alone first with
# DRY_RUN=0 to materialize the splits before submitting the rest.
#
# DRY_RUN=1: print what each task would do (training command or reuse),
# without running python or touching disk.
#
# EPOCHS env var overrides the default 300 (e.g. EPOCHS=2 for a smoke test).

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
REPO_ROOT=/users/mbredber/p3_SUPLAT
PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
EPOCHS="${EPOCHS:-300}"

# =============================================================================
# GRID DEFINITION  (32 = 2^5) — identical to sbatch_hpsweep.sh
# =============================================================================
PD_VALUES=(128 512)
PD_TAGS=("pd128" "pd512")

WD_FLOATS=("0.0001" "0.001")
WD_TAGS=("wd1e-4" "wd1e-3")

LR_SCHEDULES=("constant" "step")
LR_TAGS=("lrconst" "lrstep")

AUG_VALUES=("quart_ext" "quart")
AUG_TAGS=("qext" "qsmp")

VIC_TAGS=("v0" "v1")

# Index arithmetic:  i = 0..31
#   pd_i  = i / 16          (0=pd128, 1=pd512)
#   aug_i = (i % 16) / 8    (0=quart_ext, 1=quart)
#   vic_i = (i % 8) / 4     (0=vic_off, 1=vic_on)
#   wd_i  = (i % 4) / 2     (0=wd1e-4, 1=wd1e-3)
#   lr_i  = i % 2           (0=constant, 1=step)
i=${SLURM_ARRAY_TASK_ID}
pd_i=$(( i / 16 ))
aug_i=$(( (i % 16) / 8 ))
vic_i=$(( (i % 8) / 4 ))
wd_i=$(( (i % 4) / 2 ))
lr_i=$(( i % 2 ))

SWEEP_ROOT="outputs/hyperparameter_tuning_nested_seed2"
RUNS_ROOT="${SWEEP_ROOT}/byol_runs"

RUN_NAME="${PD_TAGS[$pd_i]}_${AUG_TAGS[$aug_i]}_${VIC_TAGS[$vic_i]}_${WD_TAGS[$wd_i]}_${LR_TAGS[$lr_i]}"

echo "Run: ${RUN_NAME}  (pd=${PD_VALUES[$pd_i]}  aug=${AUG_VALUES[$aug_i]}  vic_i=${vic_i}  wd=${WD_FLOATS[$wd_i]}  lr_sched=${LR_SCHEDULES[$lr_i]})"

# =============================================================================
# VICReg flags
# =============================================================================
if [ $vic_i -eq 0 ]; then
    VIC_FLAGS=(--vicreg-var-weight 0.0 --vicreg-cov-weight 0.0)
else
    VIC_FLAGS=(--vicreg-var-weight 2.0 --vicreg-cov-weight 0.2 --vicreg-gamma 0.25)
fi

# =============================================================================
# REUSE CHECK — pd128_qext_v1_wd1e-3_lrconst at sw=0/f=1 is already trained
# as the production seed-2 backbone (jobs/sbatch_byol_cv5.sh, array index 0):
#   $PERSIST_DIR/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2/
# Same model-type/projector/projection-dim/augmentation/vicreg/weight-decay/
# lr-schedule/ema/weighting/batch-size/epochs/lr/training-seed/data-seed/
# supervision-weight/f-label as what this script would submit for that
# config — reuse it instead of retraining.
# =============================================================================
PROD_BACKBONE_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"

if [ "${RUN_NAME}" = "pd128_qext_v1_wd1e-3_lrconst" ] && [ -f "${PROD_BACKBONE_DIR}/cv_summary.json" ]; then
    echo "[REUSE] ${RUN_NAME}: matches existing production sw0 backbone — skipping training"
    echo "[REUSE] source: ${PROD_BACKBONE_DIR}"
    RUN_DIR="${PROD_BACKBONE_DIR}"
else
    CMD=(python scripts/train_byol.py
        --run-name            "${RUN_NAME}"
        --output-dir          "${SWEEP_ROOT}"
        --model-type          efficientnet-b0
        --projector           mlp
        --projection-dim      "${PD_VALUES[$pd_i]}"
        --augmentation        "${AUG_VALUES[$aug_i]}"
        --supervision-weight  0.0
        --f-label             1.0
        --ema-decay           0.996
        --weighting           closest
        --batch-size          512
        --epochs              "${EPOCHS}"
        --training-seed       2
        --data-seed           2
        --lr                  3e-4
        --lr-schedule         "${LR_SCHEDULES[$lr_i]}"
        --weight-decay        "${WD_FLOATS[$wd_i]}"
        --num-workers         4
        --cross-val
        "${VIC_FLAGS[@]}"
    )

    echo "[CMD] ${CMD[*]}"

    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
        RUN_DIR=$(ls -dt "${RUNS_ROOT}/${RUN_NAME}_"* 2>/dev/null | head -1)
        if [ -z "${RUN_DIR}" ]; then
            echo "ERROR: Could not find run dir matching ${RUNS_ROOT}/${RUN_NAME}_*"
            exit 1
        fi
        echo "Run dir: ${RUN_DIR}"
    fi
fi

echo ""
echo "END: $(date)"
