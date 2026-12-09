#!/bin/bash
#SBATCH --job-name=recalibrate_bn_nested_v1
#SBATCH --account=sk036
#SBATCH --array=0-94
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/preciseBN/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/preciseBN/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# NOTE (see CLAUDE.md's "SLURM log placement" rule): sbatch does NOT
# create missing --output/--error directories. Run this before
# submitting:
#   mkdir -p outputs/logs/nested_v1/preciseBN

# Recalibrates BatchNorm running statistics ("precise BN") and
# re-extracts embeddings for all 95 backbones
# scripts/list_preciseBN_backbones.py enumerates: 65 _labelfix + 25
# sw=0.0 production backbones in final_byol/, plus the 5
# tuning-view backbones the heads_v1/knn_rf_v1 TUNING grids and
# scripts/hyperparameter_sweep/select_v1_nested_seed2.py used. See
# scripts/recalibrate_bn.py's own module docstring for the full
# mechanism (BatchNorm running stats drift away from a value consistent
# with the learned weights whenever supervision_weight>0 -- the
# 2026-12-07 collapse diagnosis).
#
# Per task:
#   1. scripts/recalibrate_bn.py -> byol_model_best_preciseBN.pt (never
#      overwrites byol_model_best.pt).
#   2. scripts/extract_cv_projections.py --byol-subdir-name byol_preciseBN
#      (never touches data/byol/), adding --augmentation quart_ext_nonoise
#      --k-views 10 --aug-seed-base 1000 whenever
#      scripts/list_preciseBN_backbones.py says this (fold, sw, f) needs
#      it (some selected head group reads it; for the 5 tuning-view
#      backbones, unconditionally -- the heads_v1 TUNING grid sweeps aug
#      on every fold regardless of what later gets selected).
#   3. scripts/compute_rankme_before_after.py writes ONE row -- this
#      task's OWN file under rankme_rows/<key>.csv, never a shared file,
#      to avoid concurrent-write corruption across array tasks -- with
#      standardized RankMe (encoder + projection) before vs after.
# Merge all 95 rows into one CSV AFTER the whole array finishes (NOT part
# of this job):
#   python scripts/merge_rankme_csv.py \
#       --rows-dir outputs/logs/nested_v1/preciseBN/rankme_rows \
#       --out-csv  outputs/logs/nested_v1/preciseBN/rankme_summary.csv
#
# Resumable: skips recalibration if byol_model_best_preciseBN.pt already
# exists; skips extraction only if EVERY expected file under
# data/byol_preciseBN/ already exists -- the 6 base arrays, PLUS the
# aug-view array when needs_aug=1 (fixed 2026-12-08: checking only
# labelled_train_projections.npy let labelfix_fold2_sw0.05_f0.05 report
# "[SKIP extract]" and silently never produce its aug file, because an
# earlier manual, non-aug dry-check had already written the base arrays
# -- see claude/handover-nested-cv.md); skips the whole task if its own
# rankme_rows/<key>.csv already exists. Re-running extract_cv_projections.py
# when only the aug file is missing is safe and cheap: that script has its
# own internal per-file skip logic (clean vs aug extraction are each
# independently resumable there), so it backfills just the missing piece
# rather than redoing or overwriting the already-correct base arrays.
#
# TWO-PASS CAVEAT: the 20 "sw0_fold<i>_f<F>" (F != 1) secondary entries
# depend on that SAME fold's "sw0_fold<i>_f1" primary entry having
# ALREADY recalibrated (see the IS_SECONDARY_SW0 block below) -- SLURM
# array tasks run concurrently with no ordering guarantee between
# indices, so submitting the full --array=0-94 in one go may legitimately
# fail some of these 20 with MISSING INPUT FILE if their fold's own f=1
# task hasn't finished yet within the same array.
#
# To submit with ZERO expected failures, split into two arrays chained
# with --dependency=afterok, using the index lists
# scripts/list_preciseBN_backbones.py --indices {independent,dependent}
# prints (75 and 20 indices respectively -- "independent" = no intra-array
# ordering requirement, includes every "sw0_fold<i>_f1" primary;
# "dependent" = the 20 secondary entries):
#   JOB1=$(sbatch --parsable --array=$(python scripts/list_preciseBN_backbones.py --indices independent) THIS_SCRIPT)
#   sbatch --dependency=afterok:${JOB1} --array=$(python scripts/list_preciseBN_backbones.py --indices dependent) THIS_SCRIPT
# (Re-submitting this SAME array a second time also works and is resumable
# -- everything already finished is a one-line [SKIP], not re-work -- but
# the afterok split above has no planned failures at all.)
#
# Pre-flight: verifies byol_model_best.pt and data/byol/train_index.npy
# exist for this task's backbone before doing anything; DRY_RUN reports a
# missing file instead of a real run crashing partway through.
#
# DRY_RUN=1: print every planned command without running python or
# touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-94)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"

DRY_RUN="${DRY_RUN:-0}"
IDX="${SLURM_ARRAY_TASK_ID}"

ROW=$(python scripts/list_preciseBN_backbones.py --index "${IDX}")
KEY=$(printf '%s' "${ROW}" | cut -f1)
RUN_DIR=$(printf '%s' "${ROW}" | cut -f2)
FOLD=$(printf '%s' "${ROW}" | cut -f3)
F=$(printf '%s' "${ROW}" | cut -f4)
NEEDS_AUG=$(printf '%s' "${ROW}" | cut -f5)

# sw for the RankMe CSV only (cosmetic) -- parsed from the key, which
# scripts/list_preciseBN_backbones.py names as "labelfix_fold<i>_sw<sw>_f<f>",
# "sw0_fold<i>_f<f>" (sw is always 0.0, not in the key), or "tuningview_fold<i>"
# (no single sw -- logged as "n/a").
if [[ "${KEY}" =~ ^labelfix_fold[0-9]+_sw([0-9.]+)_f ]]; then
    SW="${BASH_REMATCH[1]}"
elif [[ "${KEY}" =~ ^sw0_fold[0-9]+_f ]]; then
    SW="0.0"
else
    SW="n/a"
fi

echo "=== task ${IDX}: key=${KEY} run_dir=${RUN_DIR} fold=${FOLD} f=${F} sw=${SW} needs_aug=${NEEDS_AUG} — $(date) ==="

FOLD_DIR="${RUN_DIR}/cross_val_${FOLD}"
CKPT="${FOLD_DIR}/byol_model_best.pt"
PRECISE_CKPT="${FOLD_DIR}/byol_model_best_preciseBN.pt"
TRAIN_INDEX="${FOLD_DIR}/data/byol/train_index.npy"
ROW_CSV="outputs/logs/nested_v1/preciseBN/rankme_rows/${KEY}.csv"

if [ -f "${ROW_CSV}" ]; then
    echo "[SKIP] ${KEY}: ${ROW_CSV} already exists"
    echo "=== Done — ${KEY} — $(date) ==="
    exit 0
fi

# sw=0.0/f<1 entries ("sw0_fold<i>_f<F>" with F != "1") have NO
# byol_model_best.pt of their own -- sw=0 training is f-independent, so
# extract_cv_projections.py's original sw=0 fraction extraction always
# reused the fold's shared f=1 checkpoint and never trained its own (see
# jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh).
# Recalibration therefore happens ONLY at that fold's own sw0_f1 entry
# (one of this SAME array's other 94 tasks) -- this task reuses ITS
# resulting preciseBN checkpoint for extraction, never recalibrating here.
IS_SECONDARY_SW0=0
if [[ "${KEY}" =~ ^sw0_fold[0-9]+_f(.+)$ ]] && [ "${BASH_REMATCH[1]}" != "1" ]; then
    IS_SECONDARY_SW0=1
    SHARED_RUN_DIR="${RUN_DIR/_f${F}\//_f1\/}"
    SHARED_FOLD_DIR="${SHARED_RUN_DIR}/cross_val_${FOLD}"
    SHARED_PRECISE_CKPT="${SHARED_FOLD_DIR}/byol_model_best_preciseBN.pt"
else
    SHARED_PRECISE_CKPT="${PRECISE_CKPT}"
fi

if [ "${IS_SECONDARY_SW0}" = "0" ] && [ ! -f "${CKPT}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${CKPT}"
    if [ "${DRY_RUN}" = "1" ]; then echo "=== Done (DRY_RUN) — ${KEY} ==="; exit 0; else exit 1; fi
fi
if [ ! -f "${TRAIN_INDEX}" ]; then
    echo "MISSING INPUT FILE, cannot proceed: ${TRAIN_INDEX}"
    if [ "${DRY_RUN}" = "1" ]; then echo "=== Done (DRY_RUN) — ${KEY} ==="; exit 0; else exit 1; fi
fi

# ── 1. recalibrate ──────────────────────────────────────────────────────
if [ "${IS_SECONDARY_SW0}" = "1" ]; then
    echo "[INFO] ${KEY}: sw=0.0/f<1 reuses the shared sw0/f1 checkpoint at ${SHARED_PRECISE_CKPT} -- no recalibration of its own."
    if [ ! -f "${SHARED_PRECISE_CKPT}" ]; then
        echo "MISSING INPUT FILE, cannot proceed: ${SHARED_PRECISE_CKPT} (this fold's own sw0/f1 array task must complete its recalibration first -- resubmit this array once it has)"
        if [ "${DRY_RUN}" = "1" ]; then echo "=== Done (DRY_RUN) — ${KEY} ==="; exit 0; else exit 1; fi
    fi
elif [ -f "${PRECISE_CKPT}" ]; then
    echo "[SKIP recalibrate] ${PRECISE_CKPT} already exists"
else
    CMD_RECAL=(python scripts/recalibrate_bn.py
        --run-dir "${RUN_DIR}"
        --fold "${FOLD}"
        --data-dir data/preprocessed/lotss
    )
    echo "[CMD] ${CMD_RECAL[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        "${CMD_RECAL[@]}"
        [ -f "${PRECISE_CKPT}" ] || { echo "ERROR: ${PRECISE_CKPT} missing after recalibrate_bn.py" >&2; exit 1; }
    fi
fi

# ── 2. re-extract into data/byol_preciseBN/ ─────────────────────────────
EXTRACT_DIR="${FOLD_DIR}/data/byol_preciseBN"
EXTRACTED="${EXTRACT_DIR}/labelled_train_projections.npy"
EXPECTED_EXTRACT_FILES=(
    "${EXTRACT_DIR}/train_index.npy"
    "${EXTRACT_DIR}/labelled_train_projections.npy"
    "${EXTRACT_DIR}/labelled_train_encodings.npy"
    "${EXTRACT_DIR}/test_projections.npy"
    "${EXTRACT_DIR}/test_encodings.npy"
    "${EXTRACT_DIR}/test_index.npy"
)
if [ "${NEEDS_AUG}" = "1" ]; then
    EXPECTED_EXTRACT_FILES+=("${EXTRACT_DIR}/labelled_train_projections_aug-quart_ext_nonoise.npy")
fi

EXTRACTION_COMPLETE=1
for _f in "${EXPECTED_EXTRACT_FILES[@]}"; do
    if [ ! -f "${_f}" ]; then
        EXTRACTION_COMPLETE=0
        break
    fi
done

if [ "${EXTRACTION_COMPLETE}" = "1" ]; then
    echo "[SKIP extract] all ${#EXPECTED_EXTRACT_FILES[@]} expected file(s) already exist under ${EXTRACT_DIR}"
else
    CMD_EXTRACT=(python scripts/extract_cv_projections.py
        --run-dir "${RUN_DIR}"
        --checkpoint "${SHARED_PRECISE_CKPT}"
        --data-dir data/preprocessed/lotss
        --splits-dir "${PERSIST_DIR}/outputs/data_splits/2"
        --f-label "${F}"
        --folds "${FOLD}"
        --byol-subdir-name byol_preciseBN
    )
    if [ "${NEEDS_AUG}" = "1" ]; then
        CMD_EXTRACT+=(--augmentation quart_ext_nonoise --k-views 10 --aug-seed-base 1000)
    fi
    echo "[CMD] ${CMD_EXTRACT[*]}"
    if [ "${DRY_RUN}" != "1" ]; then
        if [ ! -f "${SHARED_PRECISE_CKPT}" ]; then
            echo "ERROR: ${SHARED_PRECISE_CKPT} does not exist (recalibration step above must have been skipped due to DRY_RUN) -- cannot extract." >&2
            exit 1
        fi
        "${CMD_EXTRACT[@]}"
        for _f in "${EXPECTED_EXTRACT_FILES[@]}"; do
            [ -f "${_f}" ] || { echo "ERROR: ${_f} missing after extract_cv_projections.py" >&2; exit 1; }
        done
    fi
fi

# ── 3. RankMe before/after, one row for this task ───────────────────────
CMD_RANKME=(python scripts/compute_rankme_before_after.py
    --key "${KEY}" --fold "${FOLD}" --sw "${SW}" --f "${F}"
    --before-dir "${FOLD_DIR}/data/byol"
    --after-dir  "${FOLD_DIR}/data/byol_preciseBN"
    --out-csv    "${ROW_CSV}"
)
echo "[CMD] ${CMD_RANKME[*]}"
if [ "${DRY_RUN}" != "1" ]; then
    if [ ! -f "${EXTRACTED}" ]; then
        echo "ERROR: ${EXTRACTED} does not exist -- cannot compute RankMe." >&2
        exit 1
    fi
    "${CMD_RANKME[@]}"
fi

echo "=== Done — ${KEY} — $(date) ==="
