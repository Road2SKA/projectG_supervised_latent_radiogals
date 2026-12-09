#!/bin/bash
#SBATCH --job-name=prod_heads_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Production head training on seed-2, all 5 folds (one fold per array task),
# using the 3 head configs selected by scripts/summarise_grid_seed1.py
# --metric test --seeds 1,2,3 on the v2 grid (read from
# outputs/grids_seed1_v2/selection.json — NOT hard-coded here), now also
# passing each config's own --batch-size/--scheduler (new v2 grid axes) —
# unlike jobs/sbatch_prod_heads_seed2.sh, which only ever used the
# train_head.py defaults (batch 256, scheduler none).
#
# --time=06:00:00, with margin for batch=64: any of the 3 selected configs
# could have batch=64 (ceil(3770/64)=59 optimiser steps per virtual epoch vs.
# 15 for batch=256), so the previous ~99 runs/fold x ~20s estimate (well
# within the v1 job's --time=02:00:00, all batch=256) could run up to ~4x
# slower per run if all 3 are batch=64; 6h keeps the same style of margin.
#
# Tasks (99 = 33 (sw,f,label-set) cells x 3 head configs):
#   wsup:        sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,    initial_pure      (18)
#   fractions:   sw {0.0,0.05,0.1} x f {0.05,0.1,0.25,0.5,1}, initial_pure  (45)
#   fri_vs_frii: sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,    fri_vs_frii       (18)
#   multilabel:  sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,    initial_multilabel (18)
#
# --f is ALWAYS passed explicitly, even for the "f=1" cells: seed-2 splits
# (make_val_split_cv.py) only ever produce train_sub_idx_f{f}.npy/
# val_idx_f{f}.npy (fraction-suffixed), never a plain train_sub_idx.npy —
# unlike seed-1's make_val_split.py. Omitting --f would make train_head.py
# look for a file that doesn't exist here.
#
# Resumable: skipped per-run if test_metrics.json already exists (not just
# val_metrics.json, since --eval-test is always on here) — --overwrite is
# still passed to every python call, protecting only against a half-finished
# out_dir from a previous timed-out attempt of that exact run.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

FOLD="${SLURM_ARRAY_TASK_ID}"
BYOL_RUNS_BASE="${PERSIST_DIR}/outputs/byol_runs"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
PROD_DIR="${PERSIST_DIR}/outputs/production_seed2_v2"
SEED=1

echo "=== prod_heads_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read the 3 selected head configs from selection.json — not hard-coded ──
SEL_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection.json"
if [ ! -f "${SEL_JSON}" ]; then
    echo "ERROR: ${SEL_JSON} not found. Run jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
HEAD_CONFIG_VARS=$(python - "${SEL_JSON}" <<'PYEOF'
import json
import sys

sel = json.load(open(sys.argv[1]))
groups = {"LINEAR": "linear head", "MLP256": "MLP 256", "MLP512": "MLP 512x256"}
for prefix, key in groups.items():
    c = sel[key]["selected"]
    print(f'{prefix}_HIDDEN="{c["hidden"]}"')
    print(f'{prefix}_INPUT="{c["input"]}"')
    print(f'{prefix}_AUG="{c["aug"]}"')
    print(f'{prefix}_LR="{c["lr"]}"')
    print(f'{prefix}_WD="{c["wd"]}"')
    print(f'{prefix}_BATCH="{c["batch"]}"')
    print(f'{prefix}_SCHEDULER="{c["scheduler"]}"')
PYEOF
)
eval "${HEAD_CONFIG_VARS}"

MODEL_TAGS=(  "linear"          "mlp256"          "mlp512x256")
MODEL_HIDDEN=("${LINEAR_HIDDEN}" "${MLP256_HIDDEN}" "${MLP512_HIDDEN}")
MODEL_INPUT=( "${LINEAR_INPUT}"  "${MLP256_INPUT}"  "${MLP512_INPUT}")
MODEL_AUG=(   "${LINEAR_AUG}"    "${MLP256_AUG}"    "${MLP512_AUG}")
MODEL_LR=(    "${LINEAR_LR}"     "${MLP256_LR}"     "${MLP512_LR}")
MODEL_WD=(    "${LINEAR_WD}"     "${MLP256_WD}"     "${MLP512_WD}")
MODEL_BATCH=( "${LINEAR_BATCH}"  "${MLP256_BATCH}"  "${MLP512_BATCH}")
MODEL_SCHEDULER=("${LINEAR_SCHEDULER}" "${MLP256_SCHEDULER}" "${MLP512_SCHEDULER}")

echo "Selected configs:"
for m in "${!MODEL_TAGS[@]}"; do
    echo "  ${MODEL_TAGS[$m]}: hidden='${MODEL_HIDDEN[$m]}' input=${MODEL_INPUT[$m]} " \
         "aug=${MODEL_AUG[$m]} lr=${MODEL_LR[$m]} wd=${MODEL_WD[$m]} " \
         "batch=${MODEL_BATCH[$m]} scheduler=${MODEL_SCHEDULER[$m]}"
done

# ── build the flat (task, sw, f, label_set) list — 33 cells x 3 models = 99 ──
TASKS=()
SWS=()
FS=()
LABEL_SETS=()

for sw in 0.0 0.05 0.1 0.5 1.0 10.0; do
    TASKS+=("wsup"); SWS+=("${sw}"); FS+=("1"); LABEL_SETS+=("initial_pure")
done
for sw in 0.0 0.05 0.1; do
    for f in 0.05 0.1 0.25 0.5 1; do
        TASKS+=("fractions"); SWS+=("${sw}"); FS+=("${f}"); LABEL_SETS+=("initial_pure")
    done
done
for sw in 0.0 0.05 0.1 0.5 1.0 10.0; do
    TASKS+=("fri_vs_frii"); SWS+=("${sw}"); FS+=("1"); LABEL_SETS+=("fri_vs_frii")
done
for sw in 0.0 0.05 0.1 0.5 1.0 10.0; do
    TASKS+=("multilabel"); SWS+=("${sw}"); FS+=("1"); LABEL_SETS+=("initial_multilabel")
done

N=0
TOTAL=$(( ${#TASKS[@]} * ${#MODEL_TAGS[@]} ))

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    SW="${SWS[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    RUN_SUFFIX="sw${SW}_f${F}"
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_${RUN_SUFFIX}"
    RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_2/training_seed_2/cross_val_${FOLD}"

    for m in "${!MODEL_TAGS[@]}"; do
        N=$((N + 1))
        MODEL="${MODEL_TAGS[$m]}"
        OUT_DIR="${PROD_DIR}/${TASK}/${MODEL}/${RUN_SUFFIX}/cross_val_${FOLD}"

        if [ -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/${MODEL}/${RUN_SUFFIX}] SKIP (test_metrics.json already exists)"
            continue
        fi

        echo "[${N}/${TOTAL}] [${TASK}/${MODEL}/${RUN_SUFFIX}] running ..."
        python scripts/train_head.py \
            --run-dir "${RUN_DIR}" \
            --splits-dir "${SPLITS_DIR}" \
            --label-set "${LABEL_SET}" \
            --f "${F}" \
            --input "${MODEL_INPUT[$m]}" \
            --hidden "${MODEL_HIDDEN[$m]}" \
            --aug "${MODEL_AUG[$m]}" \
            --lr "${MODEL_LR[$m]}" \
            --wd "${MODEL_WD[$m]}" \
            --batch-size "${MODEL_BATCH[$m]}" \
            --scheduler "${MODEL_SCHEDULER[$m]}" \
            --seed "${SEED}" \
            --out-dir "${OUT_DIR}" \
            --eval-test \
            --overwrite
        echo "[${N}/${TOTAL}] [${TASK}/${MODEL}/${RUN_SUFFIX}] ran -> ${OUT_DIR}"
    done
done

echo "=== Done  fold=${FOLD} — $(date) ==="
