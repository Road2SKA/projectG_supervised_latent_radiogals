#!/bin/bash
#SBATCH --job-name=smoke_supervised_seed2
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

# Smoke-tests scripts/train_supervised.py's new production options
# (--label-set, --f, --eval-test) on real seed-2 fold-0 data, using the
# selected Supervised config (--aug off --lr 1e-3 --wd 0 --seed 1 — same as
# jobs/sbatch_determinism_check.sh) for the same 4 (f, label-set) combos as
# jobs/sbatch_smoke_head_seed2.sh:
#   (a) --f 1,    --label-set initial_pure
#   (b) --f 1,    --label-set fri_vs_frii          (same split files as (a) —
#       row_mask applied fresh per --label-set, see filter_dataset_rows())
#   (c) --f 1,    --label-set initial_multilabel   (same split files again —
#       now BCEWithLogits/sigmoid/0.5-threshold instead of CE/argmax)
#   (d) --f 0.05, --label-set initial_pure         (checks the --f
#       label-fraction path end-to-end with different split files)
#
# Unlike train_head.py, train_supervised.py has no --run-dir (it trains
# directly on images, no precomputed BYOL embeddings), so there is no "which
# byol run" dimension here — only --f/--label-set vary, both pulling from
# the SAME --splits-dir (cross_val_0).
#
# This is a smoke test, not a grid: just confirms all 3 label sets and the
# --f path run end-to-end on real data and produce sane n_train/n_val/n_test
# and macro F1 — not a hyperparameter search.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_0"
SMOKE_DIR="${PERSIST_DIR}/outputs/production_seed2/_smoke_sup"

mkdir -p "${SMOKE_DIR}"

LETTERS=(      "a"            "b"            "c"                  "d")
FS=(           "1"            "1"            "1"                  "0.05")
LABEL_SETS=(   "initial_pure" "fri_vs_frii"  "initial_multilabel" "initial_pure")

echo "=== smoke_supervised_seed2 — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "SMOKE_DIR:  ${SMOKE_DIR}"

for i in "${!LETTERS[@]}"; do
    LETTER="${LETTERS[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    OUT_DIR="${SMOKE_DIR}/${LETTER}"

    echo ""
    echo "--- (${LETTER}) f=${F}  label-set=${LABEL_SET} ---"
    python scripts/train_supervised.py \
        --splits-dir "${SPLITS_DIR}" \
        --label-set "${LABEL_SET}" \
        --f "${F}" \
        --aug off \
        --lr 1e-3 \
        --wd 0 \
        --seed 1 \
        --out-dir "${OUT_DIR}" \
        --eval-test \
        --overwrite

    python - "${OUT_DIR}" <<'PYEOF'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
with open(out_dir / "config.json") as f:
    config = json.load(f)
with open(out_dir / "val_metrics.json") as f:
    val_metrics = json.load(f)
with open(out_dir / "test_metrics.json") as f:
    test_metrics = json.load(f)

print(f"  n_train={config['n_train']}  n_val={config['n_val']}  n_test={config['n_test']}")
print(f"  val_macro_f1={val_metrics['val_macro_f1']:.4f}  "
      f"test_macro_f1={test_metrics['test_macro_f1']:.4f}")
PYEOF
done

echo ""
echo "=== Done — $(date) ==="
