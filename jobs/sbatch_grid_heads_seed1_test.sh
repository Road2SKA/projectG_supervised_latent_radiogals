#!/bin/bash
#SBATCH --job-name=grid_heads_seed1_test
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

# Same 108-config grid as jobs/sbatch_grid_heads_seed1.sh, but with
# --eval-test added: each config also gets a single, final test-set
# evaluation (test_idx.npy, initial_pure rows only) on the restored
# best-val-epoch model — see scripts/train_head.py's --eval-test. Written to
# a SEPARATE grids_seed1_test/ tree (not grids_seed1/) per train_head.py's
# --out-dir guardrail, which only accepts those two roots.
#   hidden  {"", "256", "512,256"}            x 3
#   input   {encoder, projection}              x 2
#   aug     {off, quart_ext_nonoise}           x 2
#   lr      {1e-1, 1e-3, 1e-5}                 x 3
#   wd      {0, 1e-2, 1e-1}                    x 3
#   = 108 configs, seed fixed at 1.
#
# Resumable: each config is skipped if its test_metrics.json already exists
# (not val_metrics.json — a config could have finished training/val under
# the plain grid_heads_seed1.sh run and still need its test pass here, so
# the completeness marker for THIS job is specifically the test output).
# --overwrite is still always passed to train_head.py, protecting against a
# half-finished out_dir from a previous timed-out attempt of this same
# config; it never re-does an already-test-evaluated config because the
# skip check below runs first.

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
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_test/heads"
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

echo "=== grid_heads_seed1_test — $(date) ==="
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

                    if [ -f "${OUT_DIR}/test_metrics.json" ]; then
                        echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  SKIP (test_metrics.json already exists)"
                        continue
                    fi

                    echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  running ..."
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
                        --eval-test \
                        --overwrite

                    VAL_F1=$(python -c \
                        "import json; print(json.load(open('${OUT_DIR}/val_metrics.json'))['val_macro_f1'])")
                    TEST_F1=$(python -c \
                        "import json; print(json.load(open('${OUT_DIR}/test_metrics.json'))['test_macro_f1'])")
                    echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  val_macro_f1=${VAL_F1}  test_macro_f1=${TEST_F1}"
                done
            done
        done
    done
done

echo "=== Done — $(date) ==="
