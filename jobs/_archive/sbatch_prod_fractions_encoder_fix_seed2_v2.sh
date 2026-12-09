#!/bin/bash
#SBATCH --job-name=prod_fractions_encoder_fix_seed2_v2
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Fixes the wrong-backbone bug in jobs/sbatch_prod_heads_encoder_seed2_v2.sh:
# that job hardcoded the f=1-pretrained BYOL backbone
# (pd128_..._sw<sw>_f1/.../cross_val_<i>) for EVERY cell it trained,
# including its "fractions" task cells (f != 1) -- but the established
# convention for "fractions" everywhere else in this pipeline
# (jobs/sbatch_prod_heads_seed2_v2.sh, which produced every other
# model/input combination's fractions data, including mlp256's own
# encoder-input runs) uses the F-MATCHED backbone
# (pd128_..._sw<sw>_f<f>/.../cross_val_<i>) whenever f != 1. The 80 affected
# runs (fractions / linear + mlp512x256 / encoder input / sw in {0.05, 0.1}
# / f in {0.05, 0.1, 0.25, 0.5} / 5 folds) have been quarantined to
# outputs/production_seed2_v2/_invalid_wrong_backbone/ (see the README.txt
# there) -- this job retrains exactly those 80 runs against the correct,
# f-matched backbone and writes back to the ORIGINAL (now-empty) output
# paths.
#
# Scope: linear + mlp512x256 ONLY, task="fractions", sw in {0.05, 0.1},
# f in {0.05, 0.1, 0.25, 0.5} -- 2 models x 2 sw x 4 f = 16 cells x 5 folds
# (one fold per array task) = 80 runs total, 16 runs/fold.
#
# Configs: outputs/grids_seed1_v2/selection_main.json's "linear head" /
# "MLP 512x256" entries (encoder-for-every-head policy) -- same
# hyperparameters sbatch_prod_heads_encoder_seed2_v2.sh used (that job's
# bug was ONLY the backbone path, never the hyperparameters or --f value).
#
# Output path: "fractions/<model>/sw<sw>_f<f>_input-encoder/cross_val_<i>/"
# -- IDENTICAL to the original (now-quarantined) runs' paths, which are
# empty after the quarantine move, so this is a fresh write, not an
# overwrite of anything live.
#
# --time=00:30:00: both encoder configs use batch=256 (no batch=64
# slow-down margin needed, same as sbatch_prod_heads_encoder_seed2_v2.sh),
# and only 16 runs/fold (vs. that job's 62) -- at the ~20s/run batch=256
# baseline, ~5 minutes/fold; 30 min keeps a large margin.
#
# --f is ALWAYS passed explicitly -- same reason as every other prod job:
# seed-2 splits only ever produce train_sub_idx_f{f}.npy/val_idx_f{f}.npy
# (fraction-suffixed).
#
# Resumable: skipped per-run if test_metrics.json already exists --
# --overwrite is still passed to every python call, protecting only
# against a half-finished out_dir from a previous timed-out attempt of
# that exact run.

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
TASK="fractions"
LABEL_SET="initial_pure"

echo "=== prod_fractions_encoder_fix_seed2_v2  fold=${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"

# ── read linear/mlp512x256's encoder config from selection_main.json ──────
SEL_MAIN_JSON="${PERSIST_DIR}/outputs/grids_seed1_v2/selection_main.json"
if [ ! -f "${SEL_MAIN_JSON}" ]; then
    echo "ERROR: ${SEL_MAIN_JSON} not found. Run jobs/sbatch_summarise_grid_seed1_v2.sh first." >&2
    exit 1
fi
HEAD_CONFIG_VARS=$(python - "${SEL_MAIN_JSON}" <<'PYEOF'
import json
import sys

sel_main = json.load(open(sys.argv[1]))
groups = {"LINEAR": "linear head", "MLP512": "MLP 512x256"}
for prefix, key in groups.items():
    c = sel_main[key]["selected"]
    if c["input"] != "encoder":
        sys.exit(f"ERROR: selection_main.json's {key!r} input is {c['input']!r}, "
                  "expected 'encoder' -- has the encoder-for-all-heads policy changed?")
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

echo "Encoder configs (selection_main.json):"
for m in "${!MODEL_TAGS[@]}"; do
    echo "  ${MODEL_TAGS[$m]}: hidden='${MODEL_HIDDEN[$m]}' input=encoder " \
         "aug=${MODEL_AUG[$m]} lr=${MODEL_LR[$m]} wd=${MODEL_WD[$m]} " \
         "batch=${MODEL_BATCH[$m]} scheduler=${MODEL_SCHEDULER[$m]}"
done

# ── build the flat (sw, f) list -- the 16 fixed cells, F-MATCHED backbone ──
SWS=("0.05" "0.1")
FS=("0.05" "0.1" "0.25" "0.5")

N=0
TOTAL=$(( ${#SWS[@]} * ${#FS[@]} * ${#MODEL_TAGS[@]} ))

for SW in "${SWS[@]}"; do
    for F in "${FS[@]}"; do
        RUN_SUFFIX="sw${SW}_f${F}_input-encoder"
        # The FIX: backbone pretrained at THIS SAME f, not f1.
        RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw${SW}_f${F}"
        RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_2/training_seed_2/cross_val_${FOLD}"

        for m in "${!MODEL_TAGS[@]}"; do
            N=$((N + 1))
            MODEL="${MODEL_TAGS[$m]}"
            OUT_DIR="${PROD_DIR}/${TASK}/${MODEL}/${RUN_SUFFIX}/cross_val_${FOLD}"

            if [ -f "${OUT_DIR}/test_metrics.json" ]; then
                echo "[${N}/${TOTAL}] [${TASK}/${MODEL}/${RUN_SUFFIX}] SKIP (test_metrics.json already exists)"
                continue
            fi

            echo "[${N}/${TOTAL}] [${TASK}/${MODEL}/${RUN_SUFFIX}] running (backbone: ${RUN_NAME}) ..."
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
done

echo "=== Done  fold=${FOLD} — $(date) ==="
