#!/bin/bash
#SBATCH --job-name=prod_knn_rf_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only (scikit-learn, no torch/GPU): KNN/RF seed-2 production, BOTH
# inputs (unlike jobs/sbatch_prod_heads_input_seed2_v2.sh's heads, there is
# no earlier base production run to reuse for KNN/RF -- this job trains
# input encoder AND projection fresh, each at that input's OWN best config
# from outputs/grids_seed1_v2/selection_by_input.json's "KNN"/"RF" groups
# (scripts/summarise_grid_seed1.py's KNN/RF addition -- see there).
#
# Scope: task="wsup" only, f=1 (initial_pure), sw in {0.0, 0.1}, data seed 2,
# training seed 1, all 5 folds (one fold per array task) -- 2 classifiers x
# 2 inputs x 2 sw = 8 runs/fold.
#
# Output path: outputs/production_seed2_v2/wsup/{knn,rf}/sw<sw>_f1_input-<input>/
# cross_val_<i>/ -- "input" in the run name, same convention as
# jobs/sbatch_prod_heads_input_seed2_v2.sh, so neither input's run can
# overwrite the other's.
#
# These are consumed ONLY by scripts/summarise_production_seed2.py's
# input_comparison.csv / scripts/plot_encoder_vs_projection.py -- means.csv/
# paired.csv/the forest plot stay scoped to the three heads and Supervised
# (see summarise_production_seed2.py's MAIN_OUTPUT_MODELS).
#
# --f is ALWAYS passed explicitly -- same reason as
# sbatch_prod_heads_seed2_v2.sh: seed-2 splits only ever produce
# train_sub_idx_f{f}.npy/val_idx_f{f}.npy (fraction-suffixed).
#
# Resumable: skipped per-run if test_metrics.json already exists --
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
BYOL_RUNS_BASE="${PERSIST_DIR}/outputs/byol_runs"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
PROD_DIR="${PERSIST_DIR}/outputs/production_seed2_v2"
SEED=1
TASK="wsup"
F="1"
LABEL_SET="initial_pure"

echo "=== prod_knn_rf_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read, per (classifier, input), the selected config's hyperparameters ──
# selection_by_input.json only names WHICH config won (via its own row dict,
# which has no knn_k/knn_weights/rf_* fields -- see
# scripts/summarise_grid_seed1.py's build_row_v2()); re-load that config's
# own seed_1/config.json (written by scripts/train_knn_rf.py) for the real
# hyperparameter values, rather than re-parsing them out of config_name.
#
# GRIDS_HEADS_DIR points at _live_knn_rf_configs/, NOT heads/ directly --
# heads/ (432 torch-head configs + these same KNN/RF ones) was tar'd away
# on 2026-12-06 to relieve a project-wide file-count quota (see
# outputs/grids_seed1_v2/runs.tar); only these 4 currently-selected KNN/RF
# configs' seed_1/config.json were copied out first, to this sibling dir,
# specifically so this still-live job keeps working without un-tarring.
# If selection_by_input.json's KNN/RF winners ever change, whoever updates
# that selection must also copy the new winner's seed_1/config.json here
# (or untar runs.tar).
SEL_BY_INPUT_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection_by_input.json"
GRIDS_HEADS_DIR="${PERSIST_DIR}/outputs/grids_seed1_v2/_live_knn_rf_configs"
if [ ! -f "${SEL_BY_INPUT_JSON}" ]; then
    echo "ERROR: ${SEL_BY_INPUT_JSON} not found. Run jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
CONFIG_VARS=$(python - "${SEL_BY_INPUT_JSON}" "${GRIDS_HEADS_DIR}" <<'PYEOF'
import json
import sys
from pathlib import Path

sel_by_input = json.load(open(sys.argv[1]))
grids_heads_dir = Path(sys.argv[2])

for group, prefix in [("KNN", "KNN"), ("RF", "RF")]:
    for input_value in ("encoder", "projection"):
        tag = f"{prefix}_{input_value.upper()}"
        entry = sel_by_input.get(group, {}).get(input_value)
        if entry is None:
            print(f'{tag}_CONFIG_NAME=""')
            continue
        config_name = entry["selected"]["config_name"]
        cfg = json.load(open(grids_heads_dir / config_name / "seed_1" / "config.json"))
        print(f'{tag}_CONFIG_NAME="{config_name}"')
        print(f'{tag}_INPUT="{cfg["input"]}"')
        if group == "KNN":
            print(f'{tag}_K="{cfg["knn_k"]}"')
            print(f'{tag}_WEIGHTS="{cfg["knn_weights"]}"')
        else:
            print(f'{tag}_N_EST="{cfg["rf_n_estimators"]}"')
            print(f'{tag}_MAX_DEPTH="{cfg["rf_max_depth"]}"')
            print(f'{tag}_MIN_LEAF="{cfg["rf_min_samples_leaf"]}"')
PYEOF
)
eval "${CONFIG_VARS}"

echo "Selected KNN/RF configs (both inputs):"
echo "  KNN encoder:    ${KNN_ENCODER_CONFIG_NAME}"
echo "  KNN projection: ${KNN_PROJECTION_CONFIG_NAME}"
echo "  RF  encoder:    ${RF_ENCODER_CONFIG_NAME}"
echo "  RF  projection: ${RF_PROJECTION_CONFIG_NAME}"

SWS=("0.0" "0.1")
N=0
TOTAL=8

for SW in "${SWS[@]}"; do
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw${SW}_f1"
    RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_2/training_seed_2/cross_val_${FOLD}"

    for INPUT in "encoder" "projection"; do
        N=$((N + 1))
        OUT_DIR="${PROD_DIR}/${TASK}/knn/sw${SW}_f${F}_input-${INPUT}/cross_val_${FOLD}"
        if [ -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/knn/sw${SW}_f${F}_input-${INPUT}] SKIP (test_metrics.json already exists)"
        else
            TAG="KNN_${INPUT^^}"
            K_VAR="${TAG}_K"; WEIGHTS_VAR="${TAG}_WEIGHTS"
            echo "[${N}/${TOTAL}] [${TASK}/knn/sw${SW}_f${F}_input-${INPUT}] running ..."
            python scripts/train_knn_rf.py \
                --run-dir "${RUN_DIR}" \
                --splits-dir "${SPLITS_DIR}" \
                --label-set "${LABEL_SET}" \
                --f "${F}" \
                --input "${INPUT}" \
                --classifier knn \
                --k "${!K_VAR}" \
                --weights "${!WEIGHTS_VAR}" \
                --seed "${SEED}" \
                --out-dir "${OUT_DIR}" \
                --eval-test \
                --overwrite
            echo "[${N}/${TOTAL}] [${TASK}/knn/sw${SW}_f${F}_input-${INPUT}] ran -> ${OUT_DIR}"
        fi

        N=$((N + 1))
        OUT_DIR="${PROD_DIR}/${TASK}/rf/sw${SW}_f${F}_input-${INPUT}/cross_val_${FOLD}"
        if [ -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/rf/sw${SW}_f${F}_input-${INPUT}] SKIP (test_metrics.json already exists)"
        else
            TAG="RF_${INPUT^^}"
            N_EST_VAR="${TAG}_N_EST"; MAX_DEPTH_VAR="${TAG}_MAX_DEPTH"; MIN_LEAF_VAR="${TAG}_MIN_LEAF"
            echo "[${N}/${TOTAL}] [${TASK}/rf/sw${SW}_f${F}_input-${INPUT}] running ..."
            python scripts/train_knn_rf.py \
                --run-dir "${RUN_DIR}" \
                --splits-dir "${SPLITS_DIR}" \
                --label-set "${LABEL_SET}" \
                --f "${F}" \
                --input "${INPUT}" \
                --classifier rf \
                --n-estimators "${!N_EST_VAR}" \
                --max-depth "${!MAX_DEPTH_VAR}" \
                --min-samples-leaf "${!MIN_LEAF_VAR}" \
                --seed "${SEED}" \
                --out-dir "${OUT_DIR}" \
                --eval-test \
                --overwrite
            echo "[${N}/${TOTAL}] [${TASK}/rf/sw${SW}_f${F}_input-${INPUT}] ran -> ${OUT_DIR}"
        fi
    done
done

echo "=== Done  fold=${FOLD} — $(date) ==="
