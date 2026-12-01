#!/bin/bash
#SBATCH --job-name=grid_supervised_seed1_test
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

# Same 18-config grid as jobs/sbatch_grid_supervised_seed1.sh, but with
# --eval-test added: each config also gets a single, final test-set
# evaluation (test_idx.npy, initial_pure rows only) on the restored
# best-val-epoch model — see scripts/train_supervised.py's --eval-test.
# Written to a SEPARATE grids_seed1_test/ tree (not grids_seed1/) per
# train_supervised.py's --out-dir guardrail, which only accepts those two
# roots.
#   aug {off, quart_ext_nonoise}  x 2
#   lr  {1e-1, 1e-3, 1e-5}        x 3
#   wd  {0, 1e-2, 1e-1}           x 3
#   = 18 configs, seed fixed at 1.
#
# Resumable: each config is skipped if its test_metrics.json already exists
# (not val_metrics.json — a config could have finished training/val under
# the plain grid_supervised_seed1.sh run and still need its test pass here,
# so the completeness marker for THIS job is specifically the test output).
# --overwrite is still always passed to train_supervised.py, protecting
# against a half-finished out_dir from a previous timed-out attempt of this
# same config; it never re-does an already-test-evaluated config because
# the skip check below runs first.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_test/supervised"
SEED=1

mkdir -p "${GRID_DIR}"

AUGS=("off" "quart_ext_nonoise")
LRS=("1e-1" "1e-3" "1e-5")
WDS=("0" "1e-2" "1e-1")

echo "=== grid_supervised_seed1_test — $(date) ==="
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

            if [ -f "${OUT_DIR}/test_metrics.json" ]; then
                echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  SKIP (test_metrics.json already exists)"
                continue
            fi

            echo "[${N}/${TOTAL}] [CONFIG] ${NAME}  running ..."
            python scripts/train_supervised.py \
                --splits-dir "${SPLITS_DIR}" \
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

echo "=== Done — $(date) ==="
