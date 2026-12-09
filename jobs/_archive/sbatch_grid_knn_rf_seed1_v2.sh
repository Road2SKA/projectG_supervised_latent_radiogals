#!/bin/bash
#SBATCH --job-name=grid_knn_rf_seed1_v2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only (scikit-learn, no torch/GPU): seed-1 v2 KNN/RF grid, trained on
# the SAME frozen BYOL embeddings / train_sub+val splits as
# jobs/sbatch_grid_heads_seed1_v2.sh (data seed 1, sw=0, f=1 non-CV run),
# via scripts/train_knn_rf.py. No --array -- all 32 configs x 3 seeds = 96
# runs are cheap (a single .fit()/.predict_proba() each, no epochs) and run
# sequentially in one task; RF uses n_jobs=-1 internally (hence
# --cpus-per-task=8) for its own parallelism.
#
# Grid (32 configs, no aug/lr/wd/batch/scheduler axes -- neither classifier
# uses them):
#   KNN: input {encoder,projection} x k {5,10,20,50} x weights
#        {uniform,distance}, metric=cosine -- 16 configs.
#   RF:  input {encoder,projection} x n_estimators {200,500} x max_depth
#        {None,20} x min_samples_leaf {1,5}, random_state=seed -- 16 configs.
# Each trained at --seed {1,2,3} (KNN is deterministic -- all 3 of its
# seed_<s>/ dirs will be identical -- but still written so
# scripts/summarise_grid_seed1.py's multi-seed mean/std machinery works
# unchanged for both classifiers, same as every other v2 grid group).
#
# Output into grids_seed1_v2/heads/<config_name>/seed_<s>/ -- the SAME
# directory root as the torch-head configs (scripts/summarise_grid_seed1.py's
# run_v2() scans heads_dir with KNN/RF's own expected-names lists).
#
# Resumable: a run is skipped if its test_metrics.json already exists
# (--eval-test is always passed, same convention as the heads grid);
# --overwrite is still always passed to train_knn_rf.py, protecting against
# a half-finished out_dir from a previous timed-out attempt of the same run.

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
GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_v2/heads"
TRAIN_SEEDS=(1 2 3)

mkdir -p "${GRID_DIR}"

# ── grid definitions (MUST stay in sync with scripts/summarise_grid_seed1.py) ──
INPUTS=("encoder" "projection")
KNN_KS=(5 10 20 50)
KNN_WEIGHTS=("uniform" "distance")
RF_N_ESTIMATORS=(200 500)
RF_MAX_DEPTHS=("none" "20")
RF_MIN_SAMPLES_LEAFS=(1 5)

echo "=== grid_knn_rf_seed1_v2 — $(date) ==="
echo "RUN_DIR:    ${RUN_DIR}"
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "GRID_DIR:   ${GRID_DIR}"

N=0
TOTAL=$(( (2 * 4 * 2 + 2 * 2 * 2 * 2) * ${#TRAIN_SEEDS[@]} ))   # 32 configs x 3 seeds = 96

# ── KNN: 2 input x 4 k x 2 weights = 16 configs ─────────────────────────────
for INPUT in "${INPUTS[@]}"; do
    for K in "${KNN_KS[@]}"; do
        for WEIGHTS in "${KNN_WEIGHTS[@]}"; do
            NAME="knn_${INPUT}_k${K}_w${WEIGHTS}"
            for SEED in "${TRAIN_SEEDS[@]}"; do
                N=$((N + 1))
                OUT_DIR="${GRID_DIR}/${NAME}/seed_${SEED}"
                if [ -f "${OUT_DIR}/test_metrics.json" ]; then
                    echo "[${N}/${TOTAL}] ${NAME} seed=${SEED}  SKIP (test_metrics.json already exists)"
                    continue
                fi
                echo "[${N}/${TOTAL}] ${NAME} seed=${SEED}  running ..."
                python scripts/train_knn_rf.py \
                    --run-dir "${RUN_DIR}" \
                    --splits-dir "${SPLITS_DIR}" \
                    --input "${INPUT}" \
                    --classifier knn \
                    --k "${K}" \
                    --weights "${WEIGHTS}" \
                    --seed "${SEED}" \
                    --out-dir "${OUT_DIR}" \
                    --eval-test \
                    --overwrite
                if [ ! -f "${OUT_DIR}/test_metrics.json" ]; then
                    echo "ERROR: ${NAME} seed=${SEED} finished but ${OUT_DIR}/test_metrics.json is missing -- aborting." >&2
                    exit 1
                fi
            done
        done
    done
done

# ── RF: 2 input x 2 n_estimators x 2 max_depth x 2 min_samples_leaf = 16 configs ──
for INPUT in "${INPUTS[@]}"; do
    for N_EST in "${RF_N_ESTIMATORS[@]}"; do
        for MAX_DEPTH in "${RF_MAX_DEPTHS[@]}"; do
            for MIN_LEAF in "${RF_MIN_SAMPLES_LEAFS[@]}"; do
                NAME="rf_${INPUT}_n${N_EST}_d${MAX_DEPTH}_l${MIN_LEAF}"
                for SEED in "${TRAIN_SEEDS[@]}"; do
                    N=$((N + 1))
                    OUT_DIR="${GRID_DIR}/${NAME}/seed_${SEED}"
                    if [ -f "${OUT_DIR}/test_metrics.json" ]; then
                        echo "[${N}/${TOTAL}] ${NAME} seed=${SEED}  SKIP (test_metrics.json already exists)"
                        continue
                    fi
                    echo "[${N}/${TOTAL}] ${NAME} seed=${SEED}  running ..."
                    python scripts/train_knn_rf.py \
                        --run-dir "${RUN_DIR}" \
                        --splits-dir "${SPLITS_DIR}" \
                        --input "${INPUT}" \
                        --classifier rf \
                        --n-estimators "${N_EST}" \
                        --max-depth "${MAX_DEPTH}" \
                        --min-samples-leaf "${MIN_LEAF}" \
                        --seed "${SEED}" \
                        --out-dir "${OUT_DIR}" \
                        --eval-test \
                        --overwrite
                    if [ ! -f "${OUT_DIR}/test_metrics.json" ]; then
                        echo "ERROR: ${NAME} seed=${SEED} finished but ${OUT_DIR}/test_metrics.json is missing -- aborting." >&2
                        exit 1
                    fi
                done
            done
        done
    done
done

echo "=== Done — $(date) ==="
