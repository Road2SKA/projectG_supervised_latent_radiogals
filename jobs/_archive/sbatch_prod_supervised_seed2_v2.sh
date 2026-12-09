#!/bin/bash
#SBATCH --job-name=prod_supervised_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Production Supervised (full ENB0, trained directly on images) runs on
# seed-2, all 5 folds (one fold per array task), using the Supervised config
# selected by scripts/summarise_grid_seed1.py --metric test --seeds 1,2,3 on
# the v2 grid (read from outputs/grids_seed1_v2/selection.json — NOT
# hard-coded here), now also passing its own --batch-size/--scheduler (new
# v2 grid axes) — unlike jobs/sbatch_prod_supervised_seed2.sh, which only
# ever used the train_supervised.py defaults (batch 256, scheduler none). No
# --run-dir here (train_supervised.py has none — no BYOL embeddings
# involved), so there is no "which byol run" dimension, unlike
# jobs/sbatch_prod_heads_seed2_v2.sh.
#
# --time=02:00:00, with margin for batch=64: the selected config could be
# batch=64 (ceil(3770/64)=59 optimiser steps per virtual epoch vs. 15 for
# batch=256), so the previous ~7 runs/fold x ~1-2 min estimate (well within
# the v1 job's --time=01:00:00, batch=256) could run up to ~4x slower per
# run; 2h keeps the same style of margin.
#
# Tasks (7 = 5 fractions + 1 fri_vs_frii + 1 multilabel):
#   fractions:   f {0.05,0.1,0.25,0.5,1}, initial_pure        (5)
#   fri_vs_frii: f=1,                     fri_vs_frii          (1)
#   multilabel:  f=1,                     initial_multilabel  (1)
#
# --f is ALWAYS passed explicitly, even for the "f=1" cells — same reason as
# sbatch_prod_heads_seed2_v2.sh: seed-2 splits only ever produce
# train_sub_idx_f{f}.npy/val_idx_f{f}.npy (fraction-suffixed).
#
# Resumable: skipped per-run if test_metrics.json already exists —
# --overwrite is still passed to every python call, protecting only against
# a half-finished out_dir from a previous timed-out attempt of that exact run.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

FOLD="${SLURM_ARRAY_TASK_ID}"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
PROD_DIR="${PERSIST_DIR}/outputs/production_seed2_v2"
SEED=1

echo "=== prod_supervised_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read the selected Supervised config from selection.json — not hard-coded ──
SEL_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection.json"
if [ ! -f "${SEL_JSON}" ]; then
    echo "ERROR: ${SEL_JSON} not found. Run jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
SUP_CONFIG_VARS=$(python - "${SEL_JSON}" <<'PYEOF'
import json
import sys

sel = json.load(open(sys.argv[1]))
c = sel["Supervised"]["selected"]
print(f'SUP_AUG="{c["aug"]}"')
print(f'SUP_LR="{c["lr"]}"')
print(f'SUP_WD="{c["wd"]}"')
print(f'SUP_BATCH="{c["batch"]}"')
print(f'SUP_SCHEDULER="{c["scheduler"]}"')
PYEOF
)
eval "${SUP_CONFIG_VARS}"

echo "Selected Supervised config: aug=${SUP_AUG} lr=${SUP_LR} wd=${SUP_WD} " \
     "batch=${SUP_BATCH} scheduler=${SUP_SCHEDULER}"

# ── build the flat (task, f, label_set) list — 7 cells total ────────────────
TASKS=()
FS=()
LABEL_SETS=()

for f in 0.05 0.1 0.25 0.5 1; do
    TASKS+=("fractions"); FS+=("${f}"); LABEL_SETS+=("initial_pure")
done
TASKS+=("fri_vs_frii"); FS+=("1"); LABEL_SETS+=("fri_vs_frii")
TASKS+=("multilabel");  FS+=("1"); LABEL_SETS+=("initial_multilabel")

N=0
TOTAL=${#TASKS[@]}

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    N=$((N + 1))
    OUT_DIR="${PROD_DIR}/${TASK}/supervised/f${F}/cross_val_${FOLD}"

    if [ -f "${OUT_DIR}/test_metrics.json" ]; then
        echo "[${N}/${TOTAL}] [${TASK}/supervised/f${F}] SKIP (test_metrics.json already exists)"
        continue
    fi

    echo "[${N}/${TOTAL}] [${TASK}/supervised/f${F}] running ..."
    python scripts/train_supervised.py \
        --splits-dir "${SPLITS_DIR}" \
        --label-set "${LABEL_SET}" \
        --f "${F}" \
        --aug "${SUP_AUG}" \
        --lr "${SUP_LR}" \
        --wd "${SUP_WD}" \
        --batch-size "${SUP_BATCH}" \
        --scheduler "${SUP_SCHEDULER}" \
        --seed "${SEED}" \
        --out-dir "${OUT_DIR}" \
        --eval-test \
        --overwrite
    echo "[${N}/${TOTAL}] [${TASK}/supervised/f${F}] ran -> ${OUT_DIR}"
done

echo "=== Done  fold=${FOLD} — $(date) ==="
