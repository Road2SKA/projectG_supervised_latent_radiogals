#!/bin/bash
#SBATCH --job-name=smoke_head_seed2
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

# Smoke-tests scripts/train_head.py's new production options (--label-set,
# --f, --eval-test) on real seed-2 fold-0 data, using the selected MLP 256
# config (--hidden 256 --input encoder --aug off --lr 1e-3 --wd 1e-1
# --seed 1) for 4 combinations:
#   (a) run sw0.0_f1,  --f 1,    --label-set initial_pure        (baseline: the
#       seed-1-equivalent single-label case, just on seed-2/fold0/f=1)
#   (b) run sw0.0_f1,  --f 1,    --label-set fri_vs_frii          (same split
#       files as (a) — row_mask is applied fresh per --label-set, see
#       train_head.py's dataset_rows_and_labels())
#   (c) run sw0.0_f1,  --f 1,    --label-set initial_multilabel   (same split
#       files again — now BCEWithLogits/sigmoid/0.5-threshold instead of CE/argmax)
#   (d) run sw0.05_f0.05, --f 0.05, --label-set initial_pure      (checks the
#       --f label-fraction path end-to-end with a DIFFERENT byol run/split-file
#       pair, not just --label-set)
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

BYOL_RUNS_BASE="${PERSIST_DIR}/outputs/byol_runs"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_0"
SMOKE_DIR="${PERSIST_DIR}/outputs/production_seed2/_smoke"
DATA_SEED=2

mkdir -p "${SMOKE_DIR}"

LETTERS=(      "a"            "b"            "c"                  "d")
RUN_SUFFIXES=( "sw0.0_f1"     "sw0.0_f1"     "sw0.0_f1"           "sw0.05_f0.05")
FS=(           "1"            "1"            "1"                  "0.05")
LABEL_SETS=(   "initial_pure" "fri_vs_frii"  "initial_multilabel" "initial_pure")

echo "=== smoke_head_seed2 — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "SMOKE_DIR:  ${SMOKE_DIR}"

for i in "${!LETTERS[@]}"; do
    LETTER="${LETTERS[$i]}"
    SUFFIX="${RUN_SUFFIXES[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_${SUFFIX}"
    # cross_val_0: this is a 5-fold-CV run — train_head.py expects --run-dir
    # to point straight at the fold-specific dir (it has no fold-looping
    # logic of its own, unlike extract_cv_projections.py), and data/byol/
    # (train_index.npy etc.) lives under cross_val_0/, not directly under
    # training_seed_2/.
    RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_${DATA_SEED}/training_seed_${DATA_SEED}/cross_val_0"
    OUT_DIR="${SMOKE_DIR}/${LETTER}"

    echo ""
    echo "--- (${LETTER}) run=${SUFFIX}  f=${F}  label-set=${LABEL_SET} ---"
    python scripts/train_head.py \
        --run-dir "${RUN_DIR}" \
        --splits-dir "${SPLITS_DIR}" \
        --label-set "${LABEL_SET}" \
        --f "${F}" \
        --input encoder \
        --hidden 256 \
        --aug off \
        --lr 1e-3 \
        --wd 1e-1 \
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
