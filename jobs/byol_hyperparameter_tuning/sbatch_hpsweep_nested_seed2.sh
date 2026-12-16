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
# $SUPLAT_PERSIST_DIR/outputs) that already holds the seed-2 outer-fold splits and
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
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md,
#    01_pbn_provenance.md) ───────────────────────────────────────────────────
# INDUCTIVE=0 (default): behaviour UNCHANGED from origin/cross_val -- same
#   32-config grid, --cross-val with no --fold (all 5 folds trained inside
#   one process per array task), the [REUSE] block still applies, output
#   under outputs/grid_byol. FOLDS is read but has no effect in this mode
#   (--cross-val already covers every fold in one process).
# INDUCTIVE=1: restricts the grid to the 16 VICReg-ON ("v1") configs only
#   (VICReg is fixed ON as a design choice -- see
#   .claude/handover-nested-cv.md item 6 / score_nested_seed2.py's own
#   select_v1_nested_seed2.py companion), no [REUSE] (every config,
#   including pd128_qext_v1_wd1e-3_lrconst, trains fresh -- the reused
#   production backbone was fitted on the FULL transductive train+test
#   pool, unusable here), one array task per (config, fold in FOLDS) with
#   an explicit --fold (so each task's checkpoint only ever sees that ONE
#   fold's own data), plus --inductive --no-precise-bn --no-timestamp
#   --pool-exclude-name val_idx_f1.npy added to every train_byol.py call.
#   --no-timestamp makes the run dir deterministic
#   (outputs/inductive/grid_byol/byol_runs/<RUN_NAME>/data_seed_2/training_seed_2/,
#   no glob needed) -- see scripts/extract_cv_projections.py's own run-dir
#   convention and jobs/byol_hyperparameter_tuning/sbatch_extract_nested_seed2.sh,
#   which reads this same dir directly, no tuningview.
# FOLDS="0 1 2 3 4" (default): space-separated fold list, only consulted
#   when INDUCTIVE=1. Nothing in this script contains a literal
#   "cross_val_0" -- every fold-dependent path is built from ${fold}.

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR are overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real repo/persist roots. Default is
# unchanged for a real sbatch submission.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"
cd "${SUPLAT_REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
EPOCHS="${EPOCHS:-300}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}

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

i=${SLURM_ARRAY_TASK_ID}

if [ "${INDUCTIVE}" = "1" ]; then
    # 16 v1-only configs x N_FOLDS folds. config_idx spans 0-15 over the
    # SAME (pd, aug, wd, lr) axes as the transductive grid, vic_i fixed to
    # 1 (VICReg ON) -- never varies, since only the 16 v1 configs run here.
    #   config_idx = i / N_FOLDS
    #   fold        = FOLDS_ARR[i % N_FOLDS]
    #   pd_i  = config_idx / 8          (0=pd128, 1=pd512)
    #   aug_i = (config_idx % 8) / 4    (0=quart_ext, 1=quart)
    #   wd_i  = (config_idx % 4) / 2    (0=wd1e-4, 1=wd1e-3)
    #   lr_i  = config_idx % 2         (0=constant, 1=step)
    N_CONFIGS=16
    config_idx=$(( i / N_FOLDS ))
    fold="${FOLDS_ARR[$(( i % N_FOLDS ))]}"
    if [ "${config_idx}" -ge "${N_CONFIGS}" ]; then
        echo "[SKIP] task ${i}: config_idx ${config_idx} >= ${N_CONFIGS} v1 configs -- not a valid task for FOLDS=${FOLDS}"
        echo "END: $(date)"
        exit 0
    fi
    pd_i=$(( config_idx / 8 ))
    aug_i=$(( (config_idx % 8) / 4 ))
    wd_i=$(( (config_idx % 4) / 2 ))
    lr_i=$(( config_idx % 2 ))
    vic_i=1
else
    # Index arithmetic:  i = 0..31
    #   pd_i  = i / 16          (0=pd128, 1=pd512)
    #   aug_i = (i % 16) / 8    (0=quart_ext, 1=quart)
    #   vic_i = (i % 8) / 4     (0=vic_off, 1=vic_on)
    #   wd_i  = (i % 4) / 2     (0=wd1e-4, 1=wd1e-3)
    #   lr_i  = i % 2           (0=constant, 1=step)
    pd_i=$(( i / 16 ))
    aug_i=$(( (i % 16) / 8 ))
    vic_i=$(( (i % 8) / 4 ))
    wd_i=$(( (i % 4) / 2 ))
    lr_i=$(( i % 2 ))
fi

if [ "${INDUCTIVE}" = "1" ]; then
    SWEEP_ROOT="outputs/inductive/grid_byol"
else
    SWEEP_ROOT="outputs/grid_byol"
fi
RUNS_ROOT="${SWEEP_ROOT}/byol_runs"

RUN_NAME="${PD_TAGS[$pd_i]}_${AUG_TAGS[$aug_i]}_${VIC_TAGS[$vic_i]}_${WD_TAGS[$wd_i]}_${LR_TAGS[$lr_i]}"

if [ "${INDUCTIVE}" = "1" ]; then
    echo "Run: ${RUN_NAME}  fold=${fold}  (pd=${PD_VALUES[$pd_i]}  aug=${AUG_VALUES[$aug_i]}  vic_i=${vic_i}  wd=${WD_FLOATS[$wd_i]}  lr_sched=${LR_SCHEDULES[$lr_i]})"
else
    echo "Run: ${RUN_NAME}  (pd=${PD_VALUES[$pd_i]}  aug=${AUG_VALUES[$aug_i]}  vic_i=${vic_i}  wd=${WD_FLOATS[$wd_i]}  lr_sched=${LR_SCHEDULES[$lr_i]})"
fi

# =============================================================================
# VICReg flags
# =============================================================================
if [ $vic_i -eq 0 ]; then
    VIC_FLAGS=(--vicreg-var-weight 0.0 --vicreg-cov-weight 0.0)
else
    VIC_FLAGS=(--vicreg-var-weight 2.0 --vicreg-cov-weight 0.2 --vicreg-gamma 0.25)
fi

if [ "${INDUCTIVE}" = "1" ]; then
    # =========================================================================
    # No [REUSE] in inductive mode -- the production sw0 backbone was fitted
    # on the full transductive train+test pool, so it is never eligible here,
    # including for pd128_qext_v1_wd1e-3_lrconst. Every one of the 16 v1
    # configs trains fresh, one fold at a time.
    # =========================================================================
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
        --fold                "${fold}"
        --inductive
        --no-precise-bn
        --no-timestamp
        --pool-exclude-name   val_idx_f1.npy
        "${VIC_FLAGS[@]}"
    )

    echo "[CMD] ${CMD[*]}"

    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD[@]}"
        RUN_DIR="${RUNS_ROOT}/${RUN_NAME}/data_seed_2/training_seed_2"
        if [ ! -d "${RUN_DIR}" ]; then
            echo "ERROR: Expected run dir not found: ${RUN_DIR}"
            exit 1
        fi
        echo "Run dir: ${RUN_DIR}"
    fi
else
    # =========================================================================
    # REUSE CHECK — pd128_qext_v1_wd1e-3_lrconst at sw=0/f=1 is already trained
    # as the production seed-2 backbone (jobs/sbatch_byol_cv5.sh, array index 0):
    #   $SUPLAT_PERSIST_DIR/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2/
    # Same model-type/projector/projection-dim/augmentation/vicreg/weight-decay/
    # lr-schedule/ema/weighting/batch-size/epochs/lr/training-seed/data-seed/
    # supervision-weight/f-label as what this script would submit for that
    # config — reuse it instead of retraining.
    # =========================================================================
    PROD_BACKBONE_DIR="${SUPLAT_PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"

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
fi

echo ""
echo "END: $(date)"
