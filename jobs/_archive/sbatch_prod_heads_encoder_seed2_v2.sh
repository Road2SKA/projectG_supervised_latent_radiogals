#!/bin/bash
#SBATCH --job-name=prod_heads_encoder_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Fills the production_seed2_v2 gap created by the encoder-for-all-heads
# decision (SSL convention: classifiers read the backbone; the projection
# head serves only the BYOL training objective -- see
# outputs/grids_seed1_v2/selection_main.json, written by
# scripts/summarise_grid_seed1.py's run_v2()). Linear and MLP (512, 256)'s
# ORIGINAL main selection (outputs/grids_seed1_v2/selection.json, still
# unchanged on disk as a record) picked PROJECTION for both, so their
# existing plain-path production runs (outputs/production_seed2_v2/<task>/
# {linear,mlp512x256}/sw<sw>_f<f>/cross_val_<i>/) are projection-based, NOT
# encoder-based -- those runs are correct for the appendix comparison and
# are NEVER touched here. MLP (256) needs nothing: its main selection was
# ALREADY encoder, so its existing plain-path runs already satisfy the new
# policy -- this job does not touch mlp256 at all.
#
# Scope: linear + mlp512x256 ONLY, at each one's own encoder-only best
# config from outputs/grids_seed1_v2/selection_by_input.json's "encoder"
# entries (the full independent per-input reselection, not the main config
# with --input flipped -- same convention as
# jobs/sbatch_prod_heads_input_seed2_v2.sh). Same 33 (sw,f,label-set) cells
# as jobs/sbatch_prod_heads_seed2_v2.sh (wsup all 6 sw, fractions 3 sw x 5 f,
# fri_vs_frii all 6 sw, multilabel all 6 sw), all 5 folds (one fold per
# array task) -- 33 cells x 2 models = 66 runs/fold requested.
#
# Output path: ALWAYS "<task>/<model>/sw<sw>_f<f>_input-encoder/cross_val_<i>/"
# -- the "_input-encoder" suffix is used for EVERY cell here (not just
# wsup/sw in {0,0.1}), so this can never collide with or overwrite the
# existing plain-path projection-based runs at the same (task, sw, f). 10 of
# the 66 cells/fold (wsup sw in {0.0, 0.1}, both models) already exist under
# this exact suffix, from jobs/sbatch_prod_heads_input_seed2_v2.sh (verified
# identical hyperparameters to selection_by_input.json's encoder entries) --
# those are skipped via the existing test_metrics.json check below, same as
# any other already-complete run. Net new work: 2 sw values x 2 models
# already done per fold, so 66 - 4 = 62 runs/fold actually execute (310
# total across all 5 folds, matching 155 missing runs/model x 2 models).
#
# --time=01:30:00: both encoder configs (linear, MLP 512x256) use batch=256
# (verified against selection_by_input.json), so NEITHER needs the batch=64
# slow-down margin jobs/sbatch_prod_heads_seed2_v2.sh/
# jobs/sbatch_prod_heads_input_seed2_v2.sh carry. At ~20s/run (the original
# batch=256 baseline) x 62 runs/fold ~= 21 minutes; 1h30 keeps a ~4x margin
# for GPU contention / cold-start overhead.
#
# --f is ALWAYS passed explicitly -- same reason as
# sbatch_prod_heads_seed2_v2.sh: seed-2 splits only ever produce
# train_sub_idx_f{f}.npy/val_idx_f{f}.npy (fraction-suffixed).
#
# Resumable: skipped per-run if test_metrics.json already exists --
# --overwrite is still passed to every python call, protecting only against
# a half-finished out_dir from a previous timed-out attempt of that exact
# run -- never against a complete run, and never against the projection
# runs at the plain (non-suffixed) path, which this script never writes to.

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

echo "=== prod_heads_encoder_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read linear/mlp512x256's OWN encoder-only best config -- not hard-coded ──
SEL_BY_INPUT_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection_by_input.json"
if [ ! -f "${SEL_BY_INPUT_JSON}" ]; then
    echo "ERROR: ${SEL_BY_INPUT_JSON} not found. Run jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
HEAD_CONFIG_VARS=$(python - "${SEL_BY_INPUT_JSON}" <<'PYEOF'
import json
import sys

sel_by_input = json.load(open(sys.argv[1]))
groups = {"LINEAR": "linear head", "MLP512": "MLP 512x256"}
for prefix, key in groups.items():
    c = sel_by_input[key]["encoder"]["selected"]
    print(f'{prefix}_HIDDEN="{c["hidden"]}"')
    print(f'{prefix}_AUG="{c["aug"]}"')
    print(f'{prefix}_LR="{c["lr"]}"')
    print(f'{prefix}_WD="{c["wd"]}"')
    print(f'{prefix}_BATCH="{c["batch"]}"')
    print(f'{prefix}_SCHEDULER="{c["scheduler"]}"')
PYEOF
)
eval "${HEAD_CONFIG_VARS}"

MODEL_TAGS=(  "linear"          "mlp512x256")
MODEL_HIDDEN=("${LINEAR_HIDDEN}" "${MLP512_HIDDEN}")
MODEL_AUG=(   "${LINEAR_AUG}"    "${MLP512_AUG}")
MODEL_LR=(    "${LINEAR_LR}"     "${MLP512_LR}")
MODEL_WD=(    "${LINEAR_WD}"     "${MLP512_WD}")
MODEL_BATCH=( "${LINEAR_BATCH}"  "${MLP512_BATCH}")
MODEL_SCHEDULER=("${LINEAR_SCHEDULER}" "${MLP512_SCHEDULER}")

echo "Encoder-only selected configs (MLP 256 needs no gap-fill -- its main "
echo "selection was already encoder):"
for m in "${!MODEL_TAGS[@]}"; do
    echo "  ${MODEL_TAGS[$m]}: hidden='${MODEL_HIDDEN[$m]}' input=encoder " \
         "aug=${MODEL_AUG[$m]} lr=${MODEL_LR[$m]} wd=${MODEL_WD[$m]} " \
         "batch=${MODEL_BATCH[$m]} scheduler=${MODEL_SCHEDULER[$m]}"
done

# ── build the flat (task, sw, f, label_set) list -- SAME 33 cells as
#    jobs/sbatch_prod_heads_seed2_v2.sh ──────────────────────────────────────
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
    RUN_SUFFIX="sw${SW}_f${F}_input-encoder"
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw${SW}_f1"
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
            --input encoder \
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
