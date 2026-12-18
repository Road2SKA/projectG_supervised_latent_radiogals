#!/bin/bash
#SBATCH --job-name=train_final_backbones_nested_seed2_v1_labelfix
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

# Fixes "early-stop contamination" found 2026-12-07 in job 5555657 (fold 0
# log): sbatch_train_final_backbones_nested_seed2_v1.sh's 65 sw>0 backbones
# (SAME grid this script reuses -- see that script's own header for the
# grid/config-resolution rationale, unchanged here) were trained with
# train_byol.py's internal --f-label stratified labelled pool, which --
# per that script's own header comment -- EQUALS train_sub_idx_f{f} u
# val_idx_f{f}, i.e. train_final_idx_f{f} u earlystop_final_idx_f{f} (the
# WHOLE labelled pool for that fold/f, not just train_final). At sw>0 this
# means every earlystop_final image's LABEL was exposed to the supervised
# friend loss during pretraining -- so a head that later early-stops on
# earlystop_final (--split-mode final) sees labels the checkpoint already
# learned to separate: observed earlystop accuracy 0.96-1.00, heads
# stopping after 1-3 virtual epochs.
#
# Fix: scripts/train_byol.py gained --labelled-pool-restrict-file (this
# session). When given train_final_idx_f{f}.npy for this exact (fold, f),
# ONLY those images' labels reach the friend loss -- images in the same
# --f-label pool but NOT in that file (i.e. earlystop_final) are routed
# through as pixels-only (unlabelled), exactly like test images already
# are. labelled_train_idx_f{f}.npy and the embeddings extracted for it are
# UNCHANGED (still cover the WHOLE pool) -- see that flag's own --help.
#
# Writes to a NEW, distinctly-named run (RUN_NAME suffixed _labelfix) --
# NOT overwriting the original (now-invalid) <config>_sw<sw>_f<f>/ dirs --
# so nothing is deleted and the old (contaminated) backbones stay
# inspectable until every downstream head/KNN/RF cell has been confirmed
# against the new ones. Production job scripts should point sw>0 cells at
# the _labelfix dirs once this (and the matching re-extraction job) has run.
#
# Same grid as the un-fixed script (13 (sw, f) pairs x 5 folds = 65 tasks):
#   sw in {0.05, 0.1, 0.5, 1, 10} @ f=1                      (5)
#   sw in {0.05, 0.1}             @ f in {0.05,0.1,0.25,0.5} (8)
# sw=0 is correctly excluded here too, for the same reason as the original
# script: sw=0 training is label-independent (supervision_weight=0 zeroes
# the friend loss entirely), so the contamination this job fixes never
# applied to it in the first place -- sw=0 backbones stay as they are.
#
# Pre-flight: verifies train_final_idx_f{F}.npy exists for this task's
# (fold, f) before training; DRY_RUN reports a missing file instead of
# training failing/crashing partway through.
#
# DRY_RUN=1: print the planned train_byol.py command (and flag any missing
# pre-flight file) without running python or touching disk.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md,
#    01_pbn_provenance.md) ───────────────────────────────────────────────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- same 65-task
#   (5 fold x 13 (sw,f)) grid, reads outputs/grid_byol/selection, writes
#   outputs/final_byol. FOLDS has no effect in this mode.
# INDUCTIVE=1: restricted to w_sup=0.1, f=1 ONLY (sw_f_idx fixed to the
#   (sw="0.1", f="1") pair -- SW_VALUES[1]/F_VALUES[1] below, unchanged
#   values, just no longer swept) -- one array task per fold in FOLDS;
#   reads outputs/inductive/grid_byol/selection, --pool-exclude-name
#   earlystop_final_idx_f1.npy (in ADDITION to the existing
#   --labelled-pool-restrict-file train_final_idx_f1.npy -- the restrict-
#   file alone only routes earlystop_final through as pixels-only
#   unlabelled; --pool-exclude-name removes it from the pool entirely, the
#   stronger inductive guarantee -- see outputs/logs/inductive/00_audit.md's
#   test_final_case_with_restrict_file_excluding_earlystop_is_6076_minus_its_size),
#   writes outputs/inductive/final_byol. --inductive/--no-precise-bn added;
#   --no-timestamp/--cross-val/--fold/--training-seed/--data-seed were
#   ALREADY present in the un-fixed command, unchanged.
#
# ── SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
#    seed_noise/) ────────────────────────────────────────────────────────────
# SEEDS (default "2", matching the single hardcoded training-seed this
#   script always used before): space-separated list of --training-seed
#   values. The array task id now decomposes as seed_idx = i % N_SEEDS,
#   fold_pos = i / N_SEEDS WHENEVER this script is already in its
#   single-(sw,f)-pair mode (INDUCTIVE=1 or SEED_NOISE_ROOT set) -- with the
#   default SEEDS="2" (N_SEEDS=1) this is arithmetically identical to the
#   pre-existing seed_idx=0/fold_pos=i mapping, so neither INDUCTIVE=0 nor
#   INDUCTIVE=1 default behavior changes. The un-restricted (INDUCTIVE=0,
#   SEED_NOISE_ROOT unset) 65-task grid branch is untouched by SEEDS
#   entirely -- it always trains at TRAINING_SEED=SEEDS_ARR[0] ("2" by
#   default).
# SEED_NOISE_ROOT (default unset): when set (e.g.
#   outputs/seed_noise/transductive or outputs/seed_noise/inductive),
#   overrides OUTPUT_TREE to "${SEED_NOISE_ROOT}/final_byol" (NOT
#   SCORING_DIR/SPLITS_ROOT -- the selected LI-BYOL config and the data
#   splits are fixed/shared across every seed replicate, never duplicated
#   under the new root) and forces the single-(sw,f)-pair restricted branch
#   regardless of INDUCTIVE, so a transductive seed-noise replicate trains
#   only the same w_sup=0.1/f=1 cell the inductive chain already restricts
#   to. Unset: OUTPUT_TREE and the task-id decomposition are EXACTLY as
#   before -- every DRY_RUN command this script prints is byte-identical to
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

# =============================================================================
# GRID: 5 folds x 13 (sw, f) pairs -- IDENTICAL to the un-fixed script
# =============================================================================
SW_VALUES=("0.05" "0.1" "0.5" "1"  "10" "0.05" "0.05" "0.05" "0.05" "0.1"  "0.1"  "0.1"  "0.1")
F_VALUES=( "1"    "1"   "1"   "1"  "1"  "0.05" "0.1"  "0.25" "0.5"  "0.05" "0.1"  "0.25" "0.5")
N_SW_F=${#SW_VALUES[@]}

i=${SLURM_ARRAY_TASK_ID}

if [ "${INDUCTIVE}" = "1" ] || [ -n "${SEED_NOISE_ROOT}" ]; then
    seed_idx=$(( i % N_SEEDS ))
    fold_pos=$(( i / N_SEEDS ))
    if [ "${fold_pos}" -ge "${N_FOLDS}" ]; then
        echo "[SKIP] task ${i}: >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
        echo "END: $(date)"
        exit 0
    fi
    fold="${FOLDS_ARR[$fold_pos]}"
    TRAINING_SEED="${SEEDS_ARR[$seed_idx]}"
    sw_f_idx=1   # SW_VALUES[1]="0.1" F_VALUES[1]="1" -- the only (sw,f) pair run in inductive/seed-noise mode
else
    fold=$(( i / N_SW_F ))
    sw_f_idx=$(( i % N_SW_F ))
    TRAINING_SEED="${SEEDS_ARR[0]}"
fi
SW="${SW_VALUES[$sw_f_idx]}"
F="${F_VALUES[$sw_f_idx]}"
F_STR="${F%.0}"

echo "fold=${fold}  sw=${SW}  f=${F}"
[ -n "${SEED_NOISE_ROOT}" ] && echo "training_seed=${TRAINING_SEED}"

# =============================================================================
# Pre-flight: the restrict-file this task needs must already exist.
# =============================================================================
RESTRICT_FILE="${SPLITS_ROOT}/cross_val_${fold}/train_final_idx_f${F_STR}.npy"
if [ ! -f "${RESTRICT_FILE}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${RESTRICT_FILE}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "END: $(date)"
        exit 0
    else
        exit 1
    fi
fi

# =============================================================================
# This fold's v1-restricted selected config (IDENTICAL resolution to the
# un-fixed script)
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

RUN_NAME="${SELECTED}_sw${SW}_f${F_STR}_labelfix"
echo "run_name=${RUN_NAME}"
echo "restrict_file=${RESTRICT_FILE}"

CMD=(python scripts/train_byol.py
    --run-name            "${RUN_NAME}"
    --output-dir          "${OUTPUT_TREE}"
    --model-type          efficientnet-b0
    --projector           mlp
    --projection-dim      "${PD}"
    --augmentation        "${AUG}"
    --supervision-weight  "${SW}"
    --f-label             "${F}"
    --labelled-pool-restrict-file "${RESTRICT_FILE}"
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
    CMD+=(--inductive --no-precise-bn --pool-exclude-name earlystop_final_idx_f1.npy)
fi

echo "[CMD] ${CMD[*]}"

if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"

    RUN_DIR="${OUTPUT_TREE}/byol_runs/${RUN_NAME}/data_seed_2/training_seed_${TRAINING_SEED}"
    FOLD_DIR="${RUN_DIR}/cross_val_${fold}"
    if [ ! -f "${FOLD_DIR}/byol_model_best.pt" ]; then
        echo "ERROR: training finished but ${FOLD_DIR}/byol_model_best.pt is missing -- aborting." >&2
        exit 1
    fi

    HIST_PATH="${FOLD_DIR}/data/byol/training_history.npy"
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
