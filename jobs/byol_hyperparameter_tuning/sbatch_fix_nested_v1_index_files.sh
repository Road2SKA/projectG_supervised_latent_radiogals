#!/bin/bash
#SBATCH --job-name=fix_nested_v1_index_files
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# PREREQUISITE for jobs/sbatch_prod_heads_nested_seed2_v1.sh's sw>0 cells:
# every one of the 65 outputs/byol_runs_nested_v1/byol_runs/*/cross_val_<i>/
# dirs (jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1.sh's
# own output) is missing train_index.npy/test_index.npy/unlabelled_index.npy
# -- train_byol.py itself NEVER writes these (only
# scripts/extract_cv_projections.py does), and no extraction pass has ever
# been run against this tree. Without them, train_head.py's
# "byol_dir / 'train_index.npy'" load fails with FileNotFoundError for
# EVERY sw>0 production cell, even though the backbone directory itself
# exists (so jobs/sbatch_prod_heads_nested_seed2_v1.sh's DRY_RUN existence
# check can't catch this -- it only checks the directory, not this file).
#
# Fix is a PURE FILE COPY, not re-extraction (no GPU, no forward pass):
# train_byol.py's own embeddings dump is written in the exact same row
# order as its own internal lab_idx/test_idx/unlab_idx (see
# _build_split_datasets_and_loaders() -- train_images_s[labelled_mask] and
# train_idx[labelled_mask] apply the IDENTICAL boolean mask to
# positionally-aligned arrays), and _save_or_verify_split() asserts that
# internal lab_idx is byte-identical to whatever
# outputs/data_splits/2/cross_val_<i>/labelled_train_idx_f{f}.npy already
# held on disk at training time -- the same invariant
# tests/test_nested_seed2_v1_labelled_set_consistency.py independently
# confirmed holds for every one of these 65 runs. So
# labelled_train_idx_f{f}.npy IS train_index.npy for this run, exactly --
# extract_cv_projections.py would recompute nothing different, just redo
# the (expensive) forward pass to re-derive numbers already on disk.
#
# unlabelled_index.npy is only copied where unlabelled_train_encodings.npy
# exists (40/65 dirs -- the f<1 fraction runs; f=1 runs have no unlabelled
# pool at all).
#
# DRY_RUN=1: print every copy this would perform without touching disk.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

DRY_RUN="${DRY_RUN:-0}"
NESTED_FINAL_ROOT="${PERSIST_DIR}/outputs/byol_runs_nested_v1/byol_runs"
SPLITS_ROOT="${PERSIST_DIR}/outputs/data_splits/2"

N=0
for RUN_DIR in "${NESTED_FINAL_ROOT}"/*/data_seed_2/training_seed_2; do
    RUN_NAME=$(basename "$(dirname "$(dirname "${RUN_DIR}")")")
    # RUN_NAME looks like <config>_sw<sw>_f<f>, optionally with a trailing
    # _labelfix (2026-12-07 early-stop-contamination fix -- see
    # sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh); pull f off
    # the end either way.
    if [[ "${RUN_NAME}" =~ _f([0-9.]+)(_labelfix)?$ ]]; then
        F="${BASH_REMATCH[1]}"
    else
        echo "ERROR: could not parse f out of run name ${RUN_NAME}" >&2
        exit 1
    fi
    for FOLD_DIR in "${RUN_DIR}"/cross_val_*; do
        FOLD=$(basename "${FOLD_DIR}" | sed 's/cross_val_//')
        BYOL_DIR="${FOLD_DIR}/data/byol"
        SPLIT_DIR="${SPLITS_ROOT}/cross_val_${FOLD}"
        N=$((N + 1))

        if [ -f "${BYOL_DIR}/train_index.npy" ]; then
            echo "[${N}] ${RUN_NAME} fold=${FOLD}  SKIP (train_index.npy already exists)"
            continue
        fi

        LAB_SRC="${SPLIT_DIR}/labelled_train_idx_f${F}.npy"
        TEST_SRC="${SPLIT_DIR}/test_idx.npy"
        UNLAB_SRC="${SPLIT_DIR}/unlabelled_train_idx_f${F}.npy"
        NEED_UNLAB=0
        [ -f "${BYOL_DIR}/unlabelled_train_encodings.npy" ] && NEED_UNLAB=1

        echo "[${N}] ${RUN_NAME} fold=${FOLD} f=${F}:"
        echo "  cp ${LAB_SRC} -> ${BYOL_DIR}/train_index.npy"
        echo "  cp ${TEST_SRC} -> ${BYOL_DIR}/test_index.npy"
        if [ "${NEED_UNLAB}" = "1" ]; then
            echo "  cp ${UNLAB_SRC} -> ${BYOL_DIR}/unlabelled_index.npy"
        fi

        if [ "${DRY_RUN}" != "1" ]; then
            [ -f "${LAB_SRC}" ] || { echo "ERROR: missing ${LAB_SRC}" >&2; exit 1; }
            [ -f "${TEST_SRC}" ] || { echo "ERROR: missing ${TEST_SRC}" >&2; exit 1; }
            cp "${LAB_SRC}" "${BYOL_DIR}/train_index.npy"
            cp "${TEST_SRC}" "${BYOL_DIR}/test_index.npy"
            if [ "${NEED_UNLAB}" = "1" ]; then
                [ -f "${UNLAB_SRC}" ] || { echo "ERROR: missing ${UNLAB_SRC}" >&2; exit 1; }
                cp "${UNLAB_SRC}" "${BYOL_DIR}/unlabelled_index.npy"
            fi
        fi
    done
done

echo "=== Done — $(date) ==="
