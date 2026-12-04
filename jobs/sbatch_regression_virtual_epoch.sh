#!/bin/bash
#SBATCH --job-name=regression_virtual_epoch
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Regression check for the virtual-epoch rewrite of scripts/train_head.py /
# scripts/train_supervised.py (continuous shuffled minibatches, validation
# every ceil(VIRTUAL_EPOCH_SAMPLES / batch_size) optimiser steps, instead of
# once per real epoch). On seed 1 (n_train = VIRTUAL_EPOCH_SAMPLES = 3770)
# with the default --batch-size 256, this is designed to reproduce the old
# per-epoch loop EXACTLY (same sample order, same step count per validation
# check) -- this job reruns the 3 configs selected in
# outputs/grids_seed1_test/selection.json (linear head, MLP 256, supervised)
# with the new code, into a separate outputs/grids_seed1_regression/ tree,
# and prints old vs. new test_macro_f1 side by side so a mismatch is obvious
# at a glance.
#
# Resumable: each config is skipped (no retrain) if its test_metrics.json
# already exists under grids_seed1_regression/ -- --overwrite is still
# always passed to the training scripts, which only protects against a
# half-finished out_dir from a previous timed-out attempt of the same config.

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
OLD_GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_test"
OLD_SELECTION="${OLD_GRID_DIR}/selection.json"
NEW_GRID_DIR="${PERSIST_DIR}/outputs/grids_seed1_regression"
SEED=1

mkdir -p "${NEW_GRID_DIR}/heads" "${NEW_GRID_DIR}/supervised"

echo "=== regression_virtual_epoch — $(date) ==="
echo "RUN_DIR:        ${RUN_DIR}"
echo "SPLITS_DIR:     ${SPLITS_DIR}"
echo "OLD_SELECTION:  ${OLD_SELECTION}"
echo "NEW_GRID_DIR:   ${NEW_GRID_DIR}"

# The 3 selected configs (outputs/grids_seed1_test/selection.json), by group
# -- hardcoded here rather than re-read from selection.json so this job
# doesn't silently re-target a different config if the grid is ever rerun
# and the selection changes.
#
# NOTE: the group-name array is deliberately NOT called GROUPS. "GROUPS" is
# a bash built-in: a dynamically-generated, effectively read-only array of
# the invoking user's group IDs (like `id -G`). Assigning to it silently
# does nothing to later reads -- `"${!GROUPS[@]}"`/`"${GROUPS[$i]}"` keep
# re-resolving to the user's REAL group-id list. That's exactly what
# happened before this fix: the loop logged "[33438]"/"[33216]" (real GIDs,
# not "linear"/"mlp256") and silently stopped after however many groups the
# user happens to have (2 here) -- the "supervised" entry at index 2 was
# never reached, with no error at all.
MODEL_GROUPS=(  "linear"                                       "mlp256"                            "supervised")
KINDS=(         "heads"                                        "heads"                              "supervised")
NAMES=(         "lin_projection_quart_ext_nonoise_lr1e-3_wd1e-1" "h256_encoder_off_lr1e-3_wd1e-1"    "off_lr1e-3_wd0")
INPUTS=(        "projection"                                    "encoder"                           "")
HIDDENS=(       ""                                              "256"                                "")
AUGS=(          "quart_ext_nonoise"                             "off"                                "off")
LRS=(           "1e-3"                                          "1e-3"                               "1e-3")
WDS=(           "1e-1"                                          "1e-1"                               "0")

echo ""
for i in "${!MODEL_GROUPS[@]}"; do
    GROUP="${MODEL_GROUPS[$i]}"
    KIND="${KINDS[$i]}"
    NAME="${NAMES[$i]}"
    OLD_OUT_DIR="${OLD_GRID_DIR}/${KIND}/${NAME}"
    NEW_OUT_DIR="${NEW_GRID_DIR}/${KIND}/${NAME}"

    if [ -f "${NEW_OUT_DIR}/test_metrics.json" ]; then
        echo "[${GROUP}] ${NAME}  SKIP (test_metrics.json already exists)"
        continue
    fi

    echo "[${GROUP}] ${NAME}  running (virtual-epoch code, --batch-size 256 --scheduler none) ..."
    if [ "${KIND}" = "heads" ]; then
        python scripts/train_head.py \
            --run-dir "${RUN_DIR}" \
            --splits-dir "${SPLITS_DIR}" \
            --input "${INPUTS[$i]}" \
            --hidden "${HIDDENS[$i]}" \
            --aug "${AUGS[$i]}" \
            --lr "${LRS[$i]}" \
            --wd "${WDS[$i]}" \
            --seed "${SEED}" \
            --batch-size 256 \
            --scheduler none \
            --out-dir "${NEW_OUT_DIR}" \
            --eval-test \
            --overwrite
    else
        python scripts/train_supervised.py \
            --splits-dir "${SPLITS_DIR}" \
            --aug "${AUGS[$i]}" \
            --lr "${LRS[$i]}" \
            --wd "${WDS[$i]}" \
            --seed "${SEED}" \
            --batch-size 256 \
            --scheduler none \
            --out-dir "${NEW_OUT_DIR}" \
            --eval-test \
            --overwrite
    fi
done

# Check every expected config actually has a test_metrics.json now (training
# may have exited 0 without producing one, or -- as happened before this fix
# -- the loop above may have silently skipped a config entirely). Report ALL
# missing ones, not just the first, then stop with a clear message.
echo ""
MISSING=()
for i in "${!MODEL_GROUPS[@]}"; do
    NEW_OUT_DIR="${NEW_GRID_DIR}/${KINDS[$i]}/${NAMES[$i]}"
    if [ ! -f "${NEW_OUT_DIR}/test_metrics.json" ]; then
        MISSING+=("[${MODEL_GROUPS[$i]}] ${NAMES[$i]} -> ${NEW_OUT_DIR}/test_metrics.json")
    fi
done
if [ "${#MISSING[@]}" -gt 0 ]; then
    echo "ERROR: missing test_metrics.json for ${#MISSING[@]}/${#MODEL_GROUPS[@]} expected config(s):" >&2
    for m in "${MISSING[@]}"; do
        echo "  ${m}" >&2
    done
    exit 1
fi

echo ""
echo "=== Old vs. new test_macro_f1 ==="
python - "${OLD_SELECTION}" "${NEW_GRID_DIR}" <<'PYEOF'
import json
import sys
from pathlib import Path

old_selection_path, new_grid_dir = sys.argv[1], Path(sys.argv[2])

with open(old_selection_path) as f:
    old_selection = json.load(f)

GROUP_LABELS = {"linear": "linear head", "mlp256": "MLP 256", "supervised": "Supervised"}
KINDS = {"linear": "heads", "mlp256": "heads", "supervised": "supervised"}

print(f"{'Model':<14s} {'Config':<48s} {'Old test F1':>12s} {'New test F1':>12s} {'Diff':>9s}")
for group, group_label in GROUP_LABELS.items():
    old_entry = old_selection[group_label]["selected"]
    name = old_entry["config_name"]
    old_f1 = old_entry["test_macro_f1"]

    new_metrics_path = new_grid_dir / KINDS[group] / name / "test_metrics.json"
    with open(new_metrics_path) as f:
        new_f1 = json.load(f)["test_macro_f1"]

    diff = new_f1 - old_f1
    print(f"{group:<14s} {name:<48s} {old_f1:>12.4f} {new_f1:>12.4f} {diff:>+9.4f}")
PYEOF

echo ""
echo "=== Done — $(date) ==="
