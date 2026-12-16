#!/bin/bash
#SBATCH --job-name=prod_knn_rf_nested_seed2_v1_pbn
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/prod_knn_rf_pbn/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/prod_knn_rf_pbn/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# precise-BN sibling of sbatch_prod_knn_rf_nested_seed2_v1.sh -- same three
# differences as jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh's header:
# BYOL_SUBDIR_NAME hardcoded to byol_preciseBN (same 12 backbone dirs, just
# reading data/byol_preciseBN/ instead of data/byol/ -- requires
# jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh to have
# completed for those backbones/folds first); KNN_RF_GRID_DIR points at
# knn_rf_v1_pbn (jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh's output);
# GRIDS_DIR (selections) and PROD_DIR point at the new grid_classifiers/selection/
# and final_classifiers/ trees -- production_nested_seed2/ is left
# untouched for audit.
#
# Original docstring (still accurate for everything else):
#
# Production (FINAL) KNN/RF on the nested-CV seed-2 pipeline, all 5 folds
# (one fold per array task) -- APPENDIX ONLY, sibling of
# jobs/sbatch_prod_heads_nested_seed2_v1.sh, same backbones
# (outputs/final_byol/), but:
#   - 4 groups (KNN/RF x encoder/projection), each with its OWN per-fold
#     selected config from outputs/grids_nested_seed2/selection_<group>_fold<i>.json
#     (jobs/byol_hyperparameter_tuning/sbatch_select_knn_rf_nested_seed2.sh,
#     restricted to the KNN_encoder/KNN_projection/RF_encoder/RF_projection
#     groups), re-looked-up in
#     outputs/grids_nested_seed2/knn_rf_v1/<name>/fold_<i>/config.json for
#     the real hyperparameter values -- same pattern as the heads job.
#   - Only sw in {0.0, 0.05, 0.1} x f=1, initial_pure (no fractions/
#     fri_vs_frii/multilabel sweep here -- appendix scope only) -- 12
#     cells/fold (3 sw x 4 groups), 60 total.
#   - CPU only (scikit-learn, no torch/GPU) -- same as
#     jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh.
#   - scripts/train_knn_rf.py's --split-mode final (train on
#     train_final_idx_f1, report on earlystop_final_idx_f1 as "val" -- KNN/RF
#     has no early-stopping LOOP either way, so this is a plain evaluation
#     split, not a monitor; train_final (not train_tuning/train_sub) is used
#     so the TRAINING DATA matches the heads production job's, for a
#     like-for-like comparison) + --eval-test (test_idx.npy, ONLY place test
#     data is ever touched) -- no --save-checkpoint equivalent exists for
#     train_knn_rf.py (sklearn models aren't checkpointed by it at all, same
#     as jobs/sbatch_grid_knn_rf_nested_seed2_v1.sh never passes one).
#
# Backbone resolution/guard: IDENTICAL to
# jobs/sbatch_prod_heads_nested_seed2_v1.sh's resolve_backbone_dir()/
# assert_backbone_matches() (same uniform final_byol/ tree, same
# f-matched-unconditionally-including-sw=0.0 guard) -- duplicated rather
# than imported to keep each job script runnable standalone.
#
# Pre-flight: verifies every file this cell's train_knn_rf.py invocation
# will read exists before running (splits files + backbone embeddings --
# no --aug file ever, since train_knn_rf.py has no --aug path at all), so
# DRY_RUN reports a missing file instead of a real run crashing partway
# through -- same technique as
# jobs/sbatch_prod_heads_nested_seed2_v1.sh's preflight_missing_files().
#
# Resumable: skipped per-run if test_metrics.json already exists.
# --overwrite is still passed to every python call, protecting only
# against a half-finished out_dir from a previous timed-out attempt.
#
# DRY_RUN=1: print every command this task would run (and which backbone
# dir it resolved, flagging any that don't exist on disk, or any missing
# input file), without running python or touching disk.
#
# SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
# seed_noise/): see sbatch_prod_heads_nested_seed2_v1_pbn.sh's header for
# the full pattern (identical here) -- SEEDS adds a seed dimension to the
# array task id (default "2", byte-identical to before); SEED_NOISE_ROOT
# (default unset) redirects PROD_DIR/NESTED_FINAL_ROOT to the new root,
# links the classifier's own --seed to this task's TRAINING_SEED, and adds
# a training_seed_<N> level to OUT_DIR.
#
# Run `mkdir -p outputs/logs/nested_v1/prod_knn_rf_pbn` before submitting
# this job -- sbatch does not create missing --output/--error directories.

# SUPLAT_PERSIST_DIR/SUPLAT_REPO_ROOT overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real persist/repo roots. Default unchanged.
export SUPLAT_PERSIST_DIR="${SUPLAT_PERSIST_DIR:-/capstor/store/cscs/ska/sk036/p3_SUPLAT}"

set -euo pipefail
: "${SUPLAT_PERSIST_DIR:?Set SUPLAT_PERSIST_DIR}"
: "${SLURM_ARRAY_TASK_ID:?This script must be submitted as a SLURM array job (--array=0-4)}"

VENV=/users/mbredber/p3_SUPLAT/.venv
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"

source "${VENV}/bin/activate"
cd "${SUPLAT_REPO_ROOT}"
mkdir -p outputs/logs/nested_v1/prod_knn_rf_pbn

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"
N_FOLDS=${#FOLDS_ARR[@]}
SEEDS="${SEEDS:-2}"
read -ra SEEDS_ARR <<< "${SEEDS}"
N_SEEDS=${#SEEDS_ARR[@]}
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % N_SEEDS ))
FOLD_POS=$(( SLURM_ARRAY_TASK_ID / N_SEEDS ))
if [ "${FOLD_POS}" -ge "${N_FOLDS}" ]; then
    echo "[SKIP] task ${SLURM_ARRAY_TASK_ID}: >= ${N_FOLDS} folds requested (FOLDS=${FOLDS})"
    exit 0
fi
FOLD="${FOLDS_ARR[$FOLD_POS]}"
TRAINING_SEED="${SEEDS_ARR[$SEED_IDX]}"
BYOL_SUBDIR_NAME="byol_preciseBN"

# ── INDUCTIVE switch (outputs/logs/inductive/00_audit.md). Task-cell
#    enumeration is unchanged in both modes -- cells with no inductive
#    backbone are skipped by this job's EXISTING missing-file guard. ──────
if [ "${INDUCTIVE}" = "1" ]; then
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/selection"
    GRIDS_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/selection"
    KNN_RF_GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/knn_rf"
    NESTED_FINAL_ROOT="${SUPLAT_PERSIST_DIR}/outputs/inductive/final_byol/byol_runs"
    PROD_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/final_classifiers"
    SPLITS_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/data_splits/2/cross_val_${FOLD}"
else
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/selection"
    GRIDS_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/selection"
    KNN_RF_GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/knn_rf"
    NESTED_FINAL_ROOT="${SUPLAT_PERSIST_DIR}/outputs/final_byol/byol_runs"
    PROD_DIR="${SUPLAT_PERSIST_DIR}/outputs/final_classifiers"
    SPLITS_DIR="${SUPLAT_PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
fi

# ── SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
#    seed_noise/) -- see sbatch_prod_heads_nested_seed2_v1_pbn.sh's header
#    for the general pattern (identical here). Unset: SEED stays the
#    original hardcoded 1, OUT_DIR is unchanged, and every DRY_RUN command
#    this script prints is byte-identical to pre-seed-noise behavior
#    (tests/test_seed_noise_jobs_dry_run.py).
SEED_NOISE_ROOT="${SEED_NOISE_ROOT:-}"

if [ -n "${SEED_NOISE_ROOT}" ]; then
    PROD_DIR="${SUPLAT_PERSIST_DIR}/${SEED_NOISE_ROOT}/final_classifiers"
    NESTED_FINAL_ROOT="${SUPLAT_PERSIST_DIR}/${SEED_NOISE_ROOT}/final_byol/byol_runs"
    SEED="${TRAINING_SEED}"
    SEED_SUBDIR="/training_seed_${TRAINING_SEED}"
else
    SEED="${SEED:-1}"
    SEED_SUBDIR=""
fi
F="1"

mkdir -p "${PROD_DIR}"

# ── this fold's v1-selected BYOL config (same as
#    jobs/sbatch_prod_heads_nested_seed2_v1.sh) ────────────────────────────
BACKBONE_CONFIG=$(python3 -c "
import json
with open('${SCORING_DIR}/selection_v1_fold${FOLD}.json') as fh:
    print(json.load(fh)['selected_config'])
")
if [ -z "${BACKBONE_CONFIG}" ]; then
    echo "ERROR: could not read selected_config from ${SCORING_DIR}/selection_v1_fold${FOLD}.json" >&2
    exit 1
fi
echo "fold ${FOLD}: backbone_config=${BACKBONE_CONFIG}"

nested_v1_sw_tag() {
    case "$1" in
        1.0)  echo "1" ;;
        10.0) echo "10" ;;
        *)    echo "$1" ;;
    esac
}

resolve_backbone_dir() {
    local SW="$1" FF="$2"
    local sw_tag suffix
    sw_tag=$(nested_v1_sw_tag "${SW}")
    suffix=""
    [ "${SW}" != "0.0" ] && suffix="_labelfix"
    echo "${NESTED_FINAL_ROOT}/${BACKBONE_CONFIG}_sw${sw_tag}_f${FF}${suffix}/data_seed_2/training_seed_${TRAINING_SEED}/cross_val_${FOLD}"
}

assert_backbone_matches() {
    local RUN_DIR="$1" SW="$2" FF="$3"
    local backbone_name
    backbone_name=$(basename "$(dirname "$(dirname "$(dirname "${RUN_DIR}")")")")
    if [[ ! "${backbone_name}" =~ _sw([0-9.]+)_f([0-9.]+)(_labelfix)?$ ]]; then
        echo "ERROR: backbone guard: could not parse (sw, f) out of ${backbone_name}" >&2
        exit 1
    fi
    local b_sw="${BASH_REMATCH[1]}" b_f="${BASH_REMATCH[2]}"
    local want_sw
    want_sw=$(nested_v1_sw_tag "${SW}")
    if [ "${b_sw}" != "${want_sw}" ]; then
        echo "ERROR: backbone guard: ${backbone_name} has sw=${b_sw}, cell wants sw=${SW}" >&2
        exit 1
    fi
    if [ "${b_f}" != "${FF}" ]; then
        echo "ERROR: backbone guard: ${backbone_name} has f=${b_f}, cell wants f=${FF}" >&2
        exit 1
    fi
}

# ── pre-flight: every file this cell's train_knn_rf.py --split-mode final
#    --eval-test invocation will read (no --aug file, ever -- see header). ──
preflight_missing_files() {
    local RUN_DIR="$1" SPLITS_DIR="$2" FF="$3" INPUT="$4"
    local feat="projections"
    [ "${INPUT}" = "encoder" ] && feat="encodings"
    local byol_dir="${RUN_DIR}/data/${BYOL_SUBDIR_NAME}"
    local needed=(
        "${SPLITS_DIR}/train_final_idx_f${FF}.npy"
        "${SPLITS_DIR}/earlystop_final_idx_f${FF}.npy"
        "${SPLITS_DIR}/test_idx.npy"
        "${byol_dir}/train_index.npy"
        "${byol_dir}/test_index.npy"
        "${byol_dir}/labelled_train_${feat}.npy"
        "${byol_dir}/test_${feat}.npy"
    )
    local p
    for p in "${needed[@]}"; do
        [ -f "${p}" ] || echo "${p}"
    done
}

# ── per-group selected hyperparameters (own selection_<group>_fold<i>.json
#    -> that config's own config.json under knn_rf_v1/) ────────────────────
GROUP_TAGS=(KNN_encoder KNN_projection RF_encoder RF_projection)
GROUP_CONFIG_VARS=$(python3 -c "
import json
groups = ['KNN_encoder','KNN_projection','RF_encoder','RF_projection']
for g in groups:
    with open('${GRIDS_DIR}/selection_' + g + '_fold${FOLD}.json') as fh:
        name = json.load(fh)['selected_config']
    with open('${KNN_RF_GRID_DIR}/' + name + '/fold_${FOLD}/config.json') as fh:
        cfg = json.load(fh)
    p = g.upper()
    print(f'{p}_NAME=\"{name}\"')
    print(f'{p}_INPUT=\"{cfg[\"input\"]}\"')
    print(f'{p}_CLASSIFIER=\"{cfg[\"classifier\"]}\"')
    if cfg['classifier'] == 'knn':
        print(f'{p}_K=\"{cfg[\"knn_k\"]}\"')
        print(f'{p}_WEIGHTS=\"{cfg[\"knn_weights\"]}\"')
    else:
        print(f'{p}_NEST=\"{cfg[\"rf_n_estimators\"]}\"')
        print(f'{p}_DEPTH=\"{cfg[\"rf_max_depth\"]}\"')
        print(f'{p}_LEAF=\"{cfg[\"rf_min_samples_leaf\"]}\"')
")
eval "${GROUP_CONFIG_VARS}"

echo "Per-group selected configs (fold ${FOLD}):"
for GROUP_TAG in "${GROUP_TAGS[@]}"; do
    P="${GROUP_TAG^^}"
    NAME_VAR="${P}_NAME"
    echo "  ${GROUP_TAG}: ${!NAME_VAR}"
done

# ── 3 sw x 4 groups = 12 cells/fold -- UNLESS SEED_NOISE_ROOT is set, in
#    which case restricted to sw in {0.0, 0.1} (see
#    sbatch_prod_heads_nested_seed2_v1_pbn.sh's identical comment -- the
#    seed-noise chain never trains an sw=0.05 backbone). Unset: identical
#    3-sw enumeration as before. ────────────────────────────────────────────
if [ -n "${SEED_NOISE_ROOT}" ]; then
    SWS=("0.0" "0.1")
else
    SWS=("0.0" "0.05" "0.1")
fi
TASK="wsup"
LABEL_SET="initial_pure"

N=0
TOTAL=$(( ${#SWS[@]} * ${#GROUP_TAGS[@]} ))
echo "=== prod_knn_rf_nested_seed2_v1 — fold ${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"
echo "Cells: ${#SWS[@]} sw x groups: ${#GROUP_TAGS[@]} = ${TOTAL}"

for SW in "${SWS[@]}"; do
    # sw>0 cells get a distinct OUT_DIR, matching resolve_backbone_dir's
    # _labelfix backbone suffix (2026-12-07 early-stop-contamination fix) --
    # see jobs/sbatch_prod_heads_nested_seed2_v1.sh's identical comment.
    RUN_SUFFIX="sw${SW}_f${F}"
    [ "${SW}" != "0.0" ] && RUN_SUFFIX="${RUN_SUFFIX}_labelfix"
    RUN_DIR=$(resolve_backbone_dir "${SW}" "${F}")

    for GROUP_TAG in "${GROUP_TAGS[@]}"; do
        N=$((N + 1))
        OUT_DIR="${PROD_DIR}/${TASK}/${GROUP_TAG}/${RUN_SUFFIX}/cross_val_${FOLD}${SEED_SUBDIR}"

        if [ -f "${OUT_DIR}/test_metrics.json" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/${GROUP_TAG}/${RUN_SUFFIX}] SKIP (test_metrics.json already exists)"
            continue
        fi

        if [ -z "${RUN_DIR}" ] || [ ! -d "${RUN_DIR}" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/${GROUP_TAG}/${RUN_SUFFIX}] BACKBONE MISSING (resolved: ${RUN_DIR:-<none>}) -- skipping"
            continue
        fi
        assert_backbone_matches "${RUN_DIR}" "${SW}" "${F}"

        P="${GROUP_TAG^^}"
        INPUT_VAR="${P}_INPUT"; CLASSIFIER_VAR="${P}_CLASSIFIER"

        MISSING=$(preflight_missing_files "${RUN_DIR}" "${SPLITS_DIR}" "${F}" "${!INPUT_VAR}")
        if [ -n "${MISSING}" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/${GROUP_TAG}/${RUN_SUFFIX}] MISSING INPUT FILE(S), skipping:"
            echo "${MISSING}" | sed 's/^/    /'
            continue
        fi

        CMD=(python scripts/train_knn_rf.py
            --run-dir           "${RUN_DIR}"
            --byol-subdir-name  "${BYOL_SUBDIR_NAME}"
            --splits-dir        "${SPLITS_DIR}"
            --label-set         "${LABEL_SET}"
            --split-mode        final
            --f                 "${F}"
            --input             "${!INPUT_VAR}"
            --classifier        "${!CLASSIFIER_VAR}"
        )
        if [ "${!CLASSIFIER_VAR}" = "knn" ]; then
            K_VAR="${P}_K"; WEIGHTS_VAR="${P}_WEIGHTS"
            CMD+=(--k "${!K_VAR}" --weights "${!WEIGHTS_VAR}")
        else
            NEST_VAR="${P}_NEST"; DEPTH_VAR="${P}_DEPTH"; LEAF_VAR="${P}_LEAF"
            CMD+=(--n-estimators "${!NEST_VAR}" --max-depth "${!DEPTH_VAR}" --min-samples-leaf "${!LEAF_VAR}")
        fi
        CMD+=(
            --seed         "${SEED}"
            --out-dir      "${OUT_DIR}"
            --eval-test
            --overwrite
        )

        echo "[${N}/${TOTAL}] [${TASK}/${GROUP_TAG}/${RUN_SUFFIX}] backbone=${RUN_DIR}"
        echo "[CMD] ${CMD[*]}"

        if [ "${DRY_RUN}" != "1" ]; then
            "${CMD[@]}"
            if [ ! -f "${OUT_DIR}/test_metrics.json" ]; then
                echo "ERROR: ${TASK}/${GROUP_TAG}/${RUN_SUFFIX} finished but ${OUT_DIR}/test_metrics.json is missing -- aborting." >&2
                exit 1
            fi
        fi
    done
done

echo "=== Done — fold ${FOLD} — $(date) ==="
