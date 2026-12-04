#!/bin/bash
#SBATCH --job-name=prod_heads_input_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Encoder-vs-projection companion to jobs/sbatch_prod_heads_seed2_v2.sh, for
# the new Fig. C.1 (scripts/plot_encoder_vs_projection.py). For each of the 3
# heads (linear, mlp256, mlp512x256), outputs/grids_seed1_v2/selection.json
# already has a run at ONE input (encoder or projection, whichever won the
# v2 grid selection) under the standard wsup/<model>/sw<sw>_f1/cross_val_<i>/
# path -- that one is NOT rerun here, it's reused as-is. This job trains only
# the OTHER input, at that input's OWN best config from
# outputs/grids_seed1_v2/selection_by_input.json (full independent
# per-input reselection -- same rule/tie-break as selection.json, restricted
# to that input -- see scripts/summarise_grid_seed1.py's run_v2()), not just
# the main-selected config with --input flipped.
#
# Scope: task="wsup" only, f=1 (initial_pure), sw in {0.0, 0.1}, data seed 2,
# training seed 1, all 5 folds (one fold per array task) -- 2 sw x 3 models
# = 6 runs/fold, vs. sbatch_prod_heads_seed2_v2.sh's full 99 runs/fold.
#
# Output path: same tree as the existing runs
# (outputs/production_seed2_v2/wsup/<model>/sw<sw>_f1/cross_val_<i>/), but
# with "_input-<input>" appended to the run-suffix directory, e.g.
# sw0.0_f1_input-encoder/, so this never overwrites the existing
# sw<sw>_f1/cross_val_<i>/ runs (which hold whichever input was already
# selected).
#
# --time=01:00:00: only 6 runs/fold (vs. 99 for the full sweep), so even at
# batch=64 (~4x slower than batch=256 per sbatch_prod_heads_seed2_v2.sh's own
# margin reasoning) this comfortably fits in well under an hour.
#
# --f is ALWAYS passed explicitly -- same reason as sbatch_prod_heads_seed2_v2.sh:
# seed-2 splits only ever produce train_sub_idx_f{f}.npy/val_idx_f{f}.npy
# (fraction-suffixed).
#
# Resumable: skipped per-run if test_metrics.json already exists -- --overwrite
# is still passed to every python call, protecting only against a
# half-finished out_dir from a previous timed-out attempt of that exact run.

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

echo "=== prod_heads_input_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read, per head, the OTHER (not-already-selected) input's own best config ──
SEL_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection.json"
SEL_BY_INPUT_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection_by_input.json"
if [ ! -f "${SEL_JSON}" ] || [ ! -f "${SEL_BY_INPUT_JSON}" ]; then
    echo "ERROR: ${SEL_JSON} and/or ${SEL_BY_INPUT_JSON} not found. Run " \
         "jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
HEAD_CONFIG_VARS=$(python - "${SEL_JSON}" "${SEL_BY_INPUT_JSON}" <<'PYEOF'
import json
import sys

sel = json.load(open(sys.argv[1]))
sel_by_input = json.load(open(sys.argv[2]))
groups = {"LINEAR": "linear head", "MLP256": "MLP 256", "MLP512": "MLP 512x256"}
for prefix, key in groups.items():
    already_selected_input = sel[key]["selected"]["input"]
    other_input = "projection" if already_selected_input == "encoder" else "encoder"
    c = sel_by_input[key][other_input]["selected"]
    print(f'{prefix}_INPUT="{c["input"]}"')
    print(f'{prefix}_HIDDEN="{c["hidden"]}"')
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

echo "Other-input configs to train (already-selected input is reused, not rerun):"
for m in "${!MODEL_TAGS[@]}"; do
    echo "  ${MODEL_TAGS[$m]}: input=${MODEL_INPUT[$m]} hidden='${MODEL_HIDDEN[$m]}' " \
         "aug=${MODEL_AUG[$m]} lr=${MODEL_LR[$m]} wd=${MODEL_WD[$m]} " \
         "batch=${MODEL_BATCH[$m]} scheduler=${MODEL_SCHEDULER[$m]}"
done

SWS=("0.0" "0.1")
N=0
TOTAL=$(( ${#SWS[@]} * ${#MODEL_TAGS[@]} ))

for SW in "${SWS[@]}"; do
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw${SW}_f1"
    RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_2/training_seed_2/cross_val_${FOLD}"

    for m in "${!MODEL_TAGS[@]}"; do
        N=$((N + 1))
        MODEL="${MODEL_TAGS[$m]}"
        RUN_SUFFIX="sw${SW}_f${F}_input-${MODEL_INPUT[$m]}"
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
