#!/bin/bash
#SBATCH --job-name=grid_heads_seed1
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Grid search over 108 classifier-head configs on precomputed seed-1 BYOL
# embeddings, via scripts/train_head.py (one config per sequential call,
# single GPU, single job):
#   hidden  {"", "256", "512,256"}            x 3
#   input   {encoder, projection}              x 2
#   aug     {off, quart_ext_nonoise}           x 2
#   lr      {1e-1, 1e-3, 1e-5}                 x 3
#   wd      {0, 1e-2, 1e-1}                    x 3
#   = 108 configs, seed fixed at 1.
#
# Resumable: each config is skipped if its val_metrics.json already exists
# (train_head.py's own --overwrite only protects against a half-finished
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

RUN_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_1/training_seed_1"
SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1/heads"
SEED=1

mkdir -p "${GRID_DIR}"

# Hidden-layer specs and their filesystem-safe name tags: "" (linear probe,
# no hidden layer) -> "lin"; a comma-separated spec has its commas swapped
# for dashes so it's a plain directory-name component, e.g. "512,256" -> "h512-256".
HIDDENS=(""    "256"  "512,256")
HIDDEN_TAGS=("lin" "h256" "h512-256")

INPUTS=("encoder" "projection")
AUGS=("off" "quart_ext_nonoise")
LRS=("1e-1" "1e-3" "1e-5")
WDS=("0" "1e-2" "1e-1")

echo "=== grid_heads_seed1 — $(date) ==="
echo "RUN_DIR:    ${RUN_DIR}"
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "GRID_DIR:   ${GRID_DIR}"

N=0
TOTAL=108
for h_idx in "${!HIDDENS[@]}"; do
    HIDDEN="${HIDDENS[$h_idx]}"       # literal value passed to --hidden
    HTAG="${HIDDEN_TAGS[$h_idx]}"     # safe tag used in the out-dir name
    for INPUT in "${INPUTS[@]}"; do
        for AUG in "${AUGS[@]}"; do
            for LR in "${LRS[@]}"; do
                for WD in "${WDS[@]}"; do
                    N=$((N + 1))
                    NAME="${HTAG}_${INPUT}_${AUG}_lr${LR}_wd${WD}"
                    OUT_DIR="${GRID_DIR}/${NAME}"

                    if [ -f "${OUT_DIR}/val_metrics.json" ]; then
                        echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  SKIP (val_metrics.json already exists)"
                        continue
                    fi

                    echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  running ..."
                    # --overwrite: safe here because the val_metrics.json check
                    # above already filtered out finished configs — this only
                    # ever clobbers a half-finished out_dir from a prior
                    # timed-out attempt of THIS SAME config.
                    python scripts/train_head.py \
                        --run-dir "${RUN_DIR}" \
                        --splits-dir "${SPLITS_DIR}" \
                        --input "${INPUT}" \
                        --hidden "${HIDDEN}" \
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
    done
done

echo "=== Done — $(date) ==="
