#!/bin/bash
#SBATCH --job-name=determinism_check
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Runs scripts/train_supervised.py TWICE with the exact same config (the
# selected Supervised config: --aug off --lr 1e-3 --wd 0 --seed 1) into two
# separate out-dirs, then compares val_macro_f1 between the two runs. Tests
# whether the determinism settings added to train_supervised.py's main()
# (CUBLAS_WORKSPACE_CONFIG, cudnn.deterministic, use_deterministic_algorithms)
# actually make two runs of the identical config/seed bit-identical, rather
# than just hoping they do.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
CHECK_DIR="${PERSIST_DIR}/outputs/grids_seed1_test/_determinism_check"

echo "=== determinism_check — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "CHECK_DIR:  ${CHECK_DIR}"

for RUN in run1 run2; do
    OUT_DIR="${CHECK_DIR}/${RUN}"
    echo ""
    echo "--- ${RUN}: training into ${OUT_DIR} ---"
    python scripts/train_supervised.py \
        --splits-dir "${SPLITS_DIR}" \
        --aug off \
        --lr 1e-3 \
        --wd 0 \
        --seed 1 \
        --out-dir "${OUT_DIR}" \
        --overwrite
done

echo ""
echo "=== val_macro_f1 comparison ==="
python - "${CHECK_DIR}/run1/val_metrics.json" "${CHECK_DIR}/run2/val_metrics.json" <<'PYEOF'
import json
import sys

path1, path2 = sys.argv[1], sys.argv[2]

with open(path1) as f:
    f1_1 = json.load(f)["val_macro_f1"]
with open(path2) as f:
    f1_2 = json.load(f)["val_macro_f1"]

print(f"run1 val_macro_f1: {f1_1!r}")
print(f"run2 val_macro_f1: {f1_2!r}")
print(f"Identical: {f1_1 == f1_2}")
PYEOF

echo "=== Done — $(date) ==="
