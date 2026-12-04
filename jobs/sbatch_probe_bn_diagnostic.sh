#!/bin/bash
#SBATCH --job-name=probe_bn_diagnostic
#SBATCH --array=0-19
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Diagnostic only (does not change any default behaviour of
# train_baseline_classifier.py) -- isolates whether leaving the FROZEN
# backbone's BatchNorm/Dropout in train() mode (the old --training_mode
# linear behaviour: model.train() is called on the whole model every epoch,
# with no exception for the frozen backbone -- confirmed by reading
# scripts/train_baseline_classifier.py's _train_one_run(), where model.train()
# at the top of the epoch loop is unconditional) materially changes linear-
# probe test macro F1, vs. forcing the backbone to .eval() (frozen BN running
# stats + no dropout) during training via the new --backbone-bn flag.
#
# Same settings as the old finetuned_sw_cv5 linear-eval runs (data seed 2,
# initial_pure, enb0, 20 epochs, batch 64, lr 1e-3 -- see
# jobs/sbatch_lineareval_byol_sw_sweep_cv5.sh), restricted to sw in {0.0, 0.1}
# and crossed with --backbone-bn {train, eval}: 2 sw x 5 folds x 2 bn modes
# = 20 tasks.
#
# Output path: train_baseline_classifier.py always inserts a fixed
# "without_generative/" path component between --run_dir and --run_name
# (since no --gen_dir is used here) -- so the ACTUAL results land at
# outputs/diagnostics/probe_bn/<bn>/sw<sw>/without_generative/cross_val_<i>/.
# A relative symlink is created at the nominal
# outputs/diagnostics/probe_bn/<bn>/sw<sw>/cross_val_<i>/ path (what this
# header advertises) pointing at that real directory, so both paths work.
#
# Resumable: train_baseline_classifier.py itself skips re-training if
# out_dir already exists (prints "Resuming existing run" and reuses the
# directory) unless --force is passed, which is never passed here.
#
# Run jobs/sbatch_summarise_probe_bn_diagnostic.sh after this array
# completes (not chained automatically -- submit it separately once all 20
# tasks have finished).

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-19)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs
export PYTHONUNBUFFERED=1

# ── decode task id: sw (outer, 2) x fold (middle, 5) x bn (inner, 2) ────────
SW_VALUES=("0.0" "0.1")
BN_VALUES=("train" "eval")
SW_IDX=$(( SLURM_ARRAY_TASK_ID / 10 ))
TASK_REM=$(( SLURM_ARRAY_TASK_ID % 10 ))
FOLD=$(( TASK_REM / 2 ))
BN_IDX=$(( TASK_REM % 2 ))
SW=${SW_VALUES[$SW_IDX]}
BN=${BN_VALUES[$BN_IDX]}

BYOL_RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw${SW}_f1"
BYOL_RUN_DIR="outputs/byol_runs/${BYOL_RUN_NAME}/data_seed_2/training_seed_2"

# Cross-val training saves per-fold checkpoints; use fold-specific one if
# available, fall back to a shared checkpoint for sw=0.0 (where all folds
# are identical) -- same fallback as jobs/sbatch_lineareval_byol_sw_sweep_cv5.sh.
FOLD_CKPT="${BYOL_RUN_DIR}/cross_val_${FOLD}/byol_model_best.pt"
SHARED_CKPT="${BYOL_RUN_DIR}/byol_model_best.pt"
if [ -f "${FOLD_CKPT}" ]; then
    BYOL_CKPT="${FOLD_CKPT}"
elif [ -f "${SHARED_CKPT}" ]; then
    BYOL_CKPT="${SHARED_CKPT}"
else
    echo "ERROR: no checkpoint found at ${FOLD_CKPT} or ${SHARED_CKPT}" >&2
    exit 1
fi

DIAG_RUN_DIR="outputs/diagnostics/probe_bn/${BN}/sw${SW}"
DIAG_RUN_NAME="cross_val_${FOLD}"
NICE_OUT_DIR="${DIAG_RUN_DIR}/${DIAG_RUN_NAME}"

echo "=== probe_bn_diagnostic  bn=${BN}  sw=${SW}  fold=${FOLD}  task=${SLURM_ARRAY_TASK_ID} — $(date) ==="
echo "Checkpoint: ${BYOL_CKPT}"
echo "Output:     ${NICE_OUT_DIR}"

python scripts/train_baseline_classifier.py \
    --run_dir         "${DIAG_RUN_DIR}" \
    --run_name        "${DIAG_RUN_NAME}" \
    --data_dir        data/preprocessed/lotss \
    --model           enb0 \
    --label_set       initial_pure \
    --epochs          20 \
    --batch_size      64 \
    --lr              1e-3 \
    --seed            2 \
    --data_seed       2 \
    --cv_fold         "${FOLD}" \
    --n_runs          1 \
    --num_workers     8 \
    --training_mode   linear \
    --backbone-bn     "${BN}" \
    --byol_run_dir    "${BYOL_RUN_DIR}" \
    --byol_checkpoint "${BYOL_CKPT}"

# Nominal path (see header comment) -- relative symlink, same parent dir.
mkdir -p "${DIAG_RUN_DIR}/without_generative"
ln -sfn "without_generative/${DIAG_RUN_NAME}" "${NICE_OUT_DIR}"

echo "=== Done  bn=${BN}  sw=${SW}  fold=${FOLD} — $(date) ==="
