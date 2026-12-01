#!/bin/bash
#SBATCH --job-name=grid_supervised_seed1
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Grid search over 18 fully-supervised ENB0 configs trained directly on
# images, via scripts/train_supervised.py (one config per sequential call,
# single GPU, single job):
#   aug {off, quart_ext_nonoise}  x 2
#   lr  {1e-1, 1e-3, 1e-5}        x 3
#   wd  {0, 1e-4, 1e-3}           x 3
#   = 18 configs, seed fixed at 1.
#
# Resumable: each config is skipped if its val_metrics.json already exists
# (train_supervised.py's --overwrite only protects against a half-finished
# out_dir from a PREVIOUS timed-out attempt of that same config — the
# val_metrics.json check below is what makes already-FINISHED configs free
# to skip on resubmission). So after a timeout, just `sbatch` this script
# again; it'll fast-forward past everything already done.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1/supervised"
SEED=1

mkdir -p "${GRID_DIR}"

AUGS=("off" "quart_ext_nonoise")
LRS=("1e-1" "1e-3" "1e-5")
WDS=("0" "1e-4" "1e-3")

echo "=== grid_supervised_seed1 — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "GRID_DIR:   ${GRID_DIR}"

N=0
TOTAL=18
for AUG in "${AUGS[@]}"; do
    for LR in "${LRS[@]}"; do
        for WD in "${WDS[@]}"; do
            N=$((N + 1))
            NAME="${AUG}_lr${LR}_wd${WD}"
            OUT_DIR="${GRID_DIR}/${NAME}"

            if [ -f "${OUT_DIR}/val_metrics.json" ]; then
                echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  SKIP (val_metrics.json already exists)"
                continue
            fi

            echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  running ..."
            # --overwrite: safe here because the val_metrics.json check above
            # already filtered out finished configs — this only ever clobbers
            # a half-finished out_dir from a prior timed-out attempt of THIS
            # SAME config.
            python scripts/train_supervised.py \
                --splits-dir "${SPLITS_DIR}" \
                --aug "${AUG}" \
                --lr "${LR}" \
                --wd "${WD}" \
                --seed "${SEED}" \
                --out-dir "${OUT_DIR}" \
                --overwrite

            VAL_F1=$(python -c \
                "import json; print(json.load(open('${OUT_DIR}/val_metrics.json'))['val_macro_f1'])")
            echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  val_macro_f1=${VAL_F1}"
        done
    done
done

echo "=== Done — $(date) ==="
