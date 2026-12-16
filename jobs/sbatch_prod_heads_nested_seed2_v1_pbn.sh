#!/bin/bash
#SBATCH --job-name=prod_heads_nested_seed2_v1_pbn
#SBATCH --array=0-4
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/prod_heads_pbn/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/prod_heads_pbn/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# precise-BN sibling of sbatch_prod_heads_nested_seed2_v1.sh. Three
# differences from that script, everything else (backbone resolution/guard,
# task cells, resumability) is UNCHANGED:
#   1. BYOL_SUBDIR_NAME is hardcoded to byol_preciseBN -- reads recalibrated
#      embeddings from data/byol_preciseBN/ inside each cell's backbone dir
#      (the SAME 90 production backbone directories as the original script;
#      only the embeddings subdir read from within them differs). Requires
#      jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh to
#      have completed recalibration+extraction for every (sw, f) backbone
#      this job's 33 task cells touch, for this fold -- a missing file here
#      is reported by preflight_missing_files() as MISSING, not a crash.
#   2. HEADS_GRID_DIR points at outputs/grid_classifiers/heads (the
#      grid rerun on recalibrated tuning backbones, jobs/sbatch_grid_heads_
#      nested_seed2_v1_pbn.sh) instead of heads_v1 -- so the hyperparameters
#      used here are the ones actually best for the recalibrated embeddings,
#      not whatever was selected before recalibration.
#   3. GRIDS_DIR (for selection_<group>_fold<i>.json) and PROD_DIR point at
#      the NEW grid_classifiers/selection/ and final_classifiers/
#      trees -- production_nested_seed2/ is left untouched for audit.
#
# Original docstring (still accurate for everything above):
#
# Production (FINAL) head training on the nested-CV seed-2 pipeline, all 5
# folds (one fold per array task). Same TASK structure as
# jobs/sbatch_prod_heads_seed2_v2.sh (33 (task,sw,f,label_set) cells), but:
#   - 6 separate head groups (Linear/MLP1/MLP2 x encoder/projection), each
#     with its OWN per-fold selected config from
#     outputs/grids_nested_seed2/selection_<group>_fold<i>.json -- unlike
#     the old pipeline's single "encoder-for-all-heads" selection.json, this
#     grid already split by input, so there is no separate input-policy
#     script needed here.
#   - --split-mode final (train on train_final_idx_f{f}, early-stop AND
#     report on earlystop_final_idx_f{f} -- NEVER train_tuning/earlystop_tuning,
#     which were only ever for hyperparameter SELECTION, already done) +
#     --eval-test (test_idx.npy, ONLY place test data is ever touched) +
#     --save-checkpoint (model.pt) -- see tests/
#     test_production_nested_seed2_v1_never_reads_tuning_splits.py for the
#     static check that this job (and train_supervised's sibling) never
#     references a tuning/earlystop_tuning file.
#
# Tasks (33 = 6 wsup + 15 fractions + 6 fri_vs_frii + 6 multilabel), per
# jobs/sbatch_prod_heads_seed2_v2.sh:
#   wsup:        sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,        initial_pure       (6)
#   fractions:   sw {0.0,0.05,0.1} x f {0.05,0.1,0.25,0.5,1}, initial_pure       (15)
#   fri_vs_frii: sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,        fri_vs_frii        (6)
#   multilabel:  sw {0.0,0.05,0.1,0.5,1.0,10.0} @ f=1,        initial_multilabel (6)
# x 6 head groups = 198 runs/fold, 990 total.
#
# Backbone resolution (resolve_backbone_dir below) -- KEEPS the backbone
# guard fixed on 2026-12-04 (outputs/production_seed2_v2/_invalid_wrong_backbone/
# README.txt / scripts/summarise_production_seed2.py's
# check_backbone_consistency()): the backbone is ALWAYS pretrained at
# exactly this cell's own (sw, f), unconditionally, including sw=0.0 -- no
# "f==1 is fine at sw==0" shortcut, which is exactly the hole that bug came
# from.
#
# ALL sw (including sw=0.0) now resolve under the SAME unified tree,
# outputs/final_byol/byol_runs/<config>_sw<sw>_f<f>/ -- as of
# 2026-12-07, jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh
# retrained sw=0.0/f=1 for every fold (that fold's own v1-selected config)
# directly into this tree and extracted f in {0.05,0.1,0.25,0.5} alongside
# it, VERIFIED bit-identical (checkpoint + all 4 embedding files) against
# whichever backbone outputs/grids_nested_seed2/ already used for that fold
# (scripts/compare_sw0_retrain_nested_seed2_v1.py) -- so this is the exact
# same model the tuning grids already used, just living in one consistent
# place instead of split across outputs/byol_runs/ (production config) and
# outputs/hyperparameter_tuning_nested_seed2/byol_runs/ (lrstep config,
# which never had f<1 extracted at all -- this unification is what makes
# that gap moot; see jobs/byol_hyperparameter_tuning/
# sbatch_extract_nested_v1_lrstep_sw0_fractions.sh's own header, NOT
# submitted). train_index.npy/test_index.npy for every sw>0.0 backbone
# (train_byol.py itself never writes them) were backfilled by
# jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh and
# independently verified against a fresh re-encode of real images
# (scripts/empirical_check_nested_v1_index_files.py) -- both already run,
# not part of this job.
#
# Resumable: skipped per-run if test_metrics.json already exists (not just
# val_metrics.json, since --eval-test is always on) -- --overwrite is still
# passed to every python call, protecting only against a half-finished
# out_dir from a previous timed-out attempt of that exact run.
#
# DRY_RUN=1: print every command this task would run (and which backbone
# dir it resolved, flagging any that don't exist on disk), without running
# python or touching disk.
#
# SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
# seed_noise/): SEEDS adds a seed dimension to the array task id (default
# "2", byte-identical to before -- see the SEED_NOISE_ROOT block below for
# the full pattern); SEED_NOISE_ROOT (default unset) redirects PROD_DIR/
# NESTED_FINAL_ROOT to the new root, links the classifier's own --seed to
# this task's TRAINING_SEED, and adds a training_seed_<N> level to OUT_DIR.
#
# Run `mkdir -p outputs/logs/nested_v1/prod_heads_pbn` before submitting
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
mkdir -p outputs/logs/nested_v1/prod_heads_pbn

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

# ── INDUCTIVE switch (outputs/logs/inductive/00_audit.md). The task-cell
#    enumeration below is UNCHANGED in both modes -- INDUCTIVE=1 never
#    trained a backbone for most (task,sw,f) cells (only wsup sw in
#    {0.0,0.1} @ f=1 exist under outputs/inductive/final_byol/ -- see
#    jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh
#    and sbatch_train_sw0_nested_seed2_v1.sh), so every other cell is
#    skipped by this job's EXISTING "resolved RUN_DIR doesn't exist ->
#    skip" guard below, with no extra cell-filtering logic needed here. ──
if [ "${INDUCTIVE}" = "1" ]; then
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_byol/selection"
    GRIDS_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/selection"
    HEADS_GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/grid_classifiers/heads"
    NESTED_FINAL_ROOT="${SUPLAT_PERSIST_DIR}/outputs/inductive/final_byol/byol_runs"
    PROD_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/final_classifiers"
    SPLITS_DIR="${SUPLAT_PERSIST_DIR}/outputs/inductive/data_splits/2/cross_val_${FOLD}"
else
    SCORING_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_byol/selection"
    GRIDS_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/selection"
    HEADS_GRID_DIR="${SUPLAT_PERSIST_DIR}/outputs/grid_classifiers/heads"
    NESTED_FINAL_ROOT="${SUPLAT_PERSIST_DIR}/outputs/final_byol/byol_runs"
    PROD_DIR="${SUPLAT_PERSIST_DIR}/outputs/final_classifiers"
    SPLITS_DIR="${SUPLAT_PERSIST_DIR}/outputs/data_splits/2/cross_val_${FOLD}"
fi

# ── SEEDS / SEED_NOISE_ROOT (seed-variance replicates, outputs/logs/
#    seed_noise/) -- see sbatch_train_final_backbones_nested_seed2_v1_
#    labelfix.sh's header for the general pattern. SEEDS (default "2",
#    the backbone training-seed this cell's backbone was trained at) adds a
#    seed dimension to the array task id: seed_idx = i % N_SEEDS,
#    fold_pos = i / N_SEEDS -- with the default SEEDS="2" (N_SEEDS=1) this
#    is identical to the pre-existing fold_pos=i mapping. SEED_NOISE_ROOT
#    (default unset) overrides PROD_DIR/NESTED_FINAL_ROOT to the new root
#    (GRIDS_DIR/HEADS_GRID_DIR/SCORING_DIR/SPLITS_DIR stay the fixed/shared
#    originals -- hyperparameter selection is never redone per seed), makes
#    the classifier's OWN --seed equal to this task's TRAINING_SEED (rather
#    than the independent hardcoded classifier seed used otherwise), and
#    appends a training_seed_<N> level to OUT_DIR so multiple seed
#    replicates under the SAME new root never collide. Unset: SEED stays
#    the original hardcoded 1, OUT_DIR is unchanged, and every DRY_RUN
#    command this script prints is byte-identical to pre-seed-noise
#    behavior (tests/test_seed_noise_jobs_dry_run.py).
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

mkdir -p "${PROD_DIR}"

# ── this fold's v1-selected BYOL config (backbone identity, same for every
#    head group -- backbone selection is per-fold only, from stage 3/4) ────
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

# ── sw-string as used under final_byol/ (no trailing .0 for
#    integer-valued non-zero sw -- "1.0"->"1", "10.0"->"10"; sw=0.0 passes
#    through unchanged via the default case, matching that tree's own
#    "..._sw0.0_f<f>" naming exactly -- see
#    jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh). ──
nested_v1_sw_tag() {
    case "$1" in
        1.0)  echo "1" ;;
        10.0) echo "10" ;;
        *)    echo "$1" ;;
    esac
}

# ── backbone resolution -- KEEPS the backbone guard (see header comment):
#    always f-matched, unconditionally, including at sw=0.0. ALL sw now
#    resolve uniformly under final_byol/ (see header comment --
#    sw=0.0 was unified there on 2026-12-07, verified bit-identical to
#    whatever the tuning grids used). sw>0 cells resolve to the
#    _labelfix backbones (2026-12-07 early-stop-contamination fix, see
#    jobs/byol_hyperparameter_tuning/
#    sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh) -- sw=0.0 is
#    untouched by that fix (sw=0 training is label-independent) and keeps
#    resolving to the original, unsuffixed backbone. ───────────────────────
resolve_backbone_dir() {
    local SW="$1" F="$2"
    local sw_tag suffix
    sw_tag=$(nested_v1_sw_tag "${SW}")
    suffix=""
    [ "${SW}" != "0.0" ] && suffix="_labelfix"
    echo "${NESTED_FINAL_ROOT}/${BACKBONE_CONFIG}_sw${sw_tag}_f${F}${suffix}/data_seed_2/training_seed_${TRAINING_SEED}/cross_val_${FOLD}"
}

# ── backbone guard: assert the resolved dir's own (sw, f), parsed back out
#    of its name exactly like scripts/summarise_production_seed2.py's
#    check_backbone_consistency(), matches this cell's (SW, F). Never
#    silently proceeds on a mismatch. Tolerates an optional trailing
#    _labelfix (see resolve_backbone_dir above) -- irrelevant to (sw, f)
#    validation, just a naming marker. ──────────────────────────────────────
assert_backbone_matches() {
    local RUN_DIR="$1" SW="$2" F="$3"
    local backbone_name
    backbone_name=$(basename "$(dirname "$(dirname "$(dirname "${RUN_DIR}")")")")
    if [[ ! "${backbone_name}" =~ _sw([0-9.]+)_f([0-9.]+)(_labelfix)?$ ]]; then
        echo "ERROR: backbone guard: could not parse (sw, f) out of ${backbone_name} -- every backbone now lives under the uniform final_byol/<config>_sw<sw>_f<f>[_labelfix]/ naming, so this should never happen" >&2
        exit 1
    fi
    local b_sw="${BASH_REMATCH[1]}" b_f="${BASH_REMATCH[2]}"
    local want_sw
    want_sw=$(nested_v1_sw_tag "${SW}")
    if [ "${b_sw}" != "${want_sw}" ]; then
        echo "ERROR: backbone guard: ${backbone_name} has sw=${b_sw}, cell wants sw=${SW}" >&2
        exit 1
    fi
    if [ "${b_f}" != "${F}" ]; then
        echo "ERROR: backbone guard: ${backbone_name} has f=${b_f}, cell wants f=${F}" >&2
        exit 1
    fi
}

# ── pre-flight: verify every file this cell's train_head.py invocation will
#    read actually exists, so DRY_RUN surfaces a missing file instead of a
#    real run crashing partway through training (caught 2026-12-07: job
#    5554564 failed on folds 0/2/3 on a missing
#    labelled_train_projections_aug-quart_ext_nonoise.npy that the backbone
#    guard above never checked for, since it only validates the backbone
#    DIRECTORY's (sw, f), not the files inside it). Mirrors train_head.py's
#    own load call sites exactly (--split-mode final + --eval-test, always
#    on here). Echoes one missing path per line; empty output means OK. ────
preflight_missing_files() {
    local RUN_DIR="$1" SPLITS_DIR="$2" F="$3" INPUT="$4" AUG="$5"
    local feat="projections"
    [ "${INPUT}" = "encoder" ] && feat="encodings"
    local byol_dir="${RUN_DIR}/data/${BYOL_SUBDIR_NAME}"
    local needed=(
        "${SPLITS_DIR}/train_final_idx_f${F}.npy"
        "${SPLITS_DIR}/earlystop_final_idx_f${F}.npy"
        "${SPLITS_DIR}/test_idx.npy"
        "${byol_dir}/train_index.npy"
        "${byol_dir}/test_index.npy"
        "${byol_dir}/labelled_train_${feat}.npy"
        "${byol_dir}/test_${feat}.npy"
    )
    if [ "${AUG}" != "off" ]; then
        needed+=("${byol_dir}/labelled_train_${feat}_aug-${AUG}.npy")
    fi
    local p
    for p in "${needed[@]}"; do
        [ -f "${p}" ] || echo "${p}"
    done
}

# ── per-group selected hyperparameters (own selection_<group>_fold<i>.json
#    -> that config's own config.json under heads_v1/) ─────────────────────
GROUP_TAGS=(Linear_encoder Linear_projection MLP1_encoder MLP1_projection MLP2_encoder MLP2_projection)
GROUP_CONFIG_VARS=$(python3 -c "
import json
groups = ['Linear_encoder','Linear_projection','MLP1_encoder','MLP1_projection','MLP2_encoder','MLP2_projection']
for g in groups:
    with open('${GRIDS_DIR}/selection_' + g + '_fold${FOLD}.json') as fh:
        name = json.load(fh)['selected_config']
    with open('${HEADS_GRID_DIR}/' + name + '/fold_${FOLD}/config.json') as fh:
        cfg = json.load(fh)
    p = g.upper()
    print(f'{p}_NAME=\"{name}\"')
    print(f'{p}_INPUT=\"{cfg[\"input\"]}\"')
    print(f'{p}_HIDDEN=\"{cfg[\"hidden\"]}\"')
    print(f'{p}_AUG=\"{cfg[\"aug\"]}\"')
    print(f'{p}_LR=\"{cfg[\"lr\"]}\"')
    print(f'{p}_WD=\"{cfg[\"wd\"]}\"')
    print(f'{p}_BATCH=\"{cfg[\"batch_size\"]}\"')
    print(f'{p}_SCHEDULER=\"{cfg[\"scheduler\"]}\"')
")
eval "${GROUP_CONFIG_VARS}"

echo "Per-group selected configs (fold ${FOLD}):"
for GROUP_TAG in "${GROUP_TAGS[@]}"; do
    P="${GROUP_TAG^^}"
    NAME_VAR="${P}_NAME"
    echo "  ${GROUP_TAG}: ${!NAME_VAR}"
done

# ── the 33 (task, sw, f, label_set) cells -- identical to
#    jobs/sbatch_prod_heads_seed2_v2.sh's own TASKS/SWS/FS/LABEL_SETS --
#    UNLESS SEED_NOISE_ROOT is set, in which case this is restricted to
#    exactly the 2 cells the seed-noise chain's final-backbone jobs ever
#    train a backbone for (task=wsup, f=1, sw in {0.0, 0.1}) -- every other
#    cell would otherwise just be enumerated, resolve to a MISSING
#    backbone, and be skipped anyway (that guard still exists and still
#    fires for any cell outside this restricted list), but never
#    enumerating them at all is clearer and matches the inductive chain's
#    own scope. Unset: identical 33-cell enumeration as before. ───────────
if [ -n "${SEED_NOISE_ROOT}" ]; then
    TASKS=("wsup" "wsup")
    SWS=("0.0" "0.1")
    FS=("1" "1")
    LABEL_SETS=("initial_pure" "initial_pure")
else
    TASKS=(); SWS=(); FS=(); LABEL_SETS=()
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
fi

N=0
TOTAL=$(( ${#TASKS[@]} * ${#GROUP_TAGS[@]} ))
echo "=== prod_heads_nested_seed2_v1 — fold ${FOLD} — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "PROD_DIR:   ${PROD_DIR}"
echo "Cells: ${#TASKS[@]} x groups: ${#GROUP_TAGS[@]} = ${TOTAL}"

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    SW="${SWS[$i]}"
    F="${FS[$i]}"
    LABEL_SET="${LABEL_SETS[$i]}"
    # sw>0 cells get a distinct OUT_DIR (matching resolve_backbone_dir's
    # _labelfix backbone suffix) so re-running against the corrected
    # backbone writes NEW results rather than being skipped by the
    # test_metrics.json-already-exists check against the OLD (invalid,
    # early-stop-contaminated) results at the un-suffixed path -- those are
    # left in place, untouched, for audit/comparison.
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
        INPUT_VAR="${P}_INPUT"; HIDDEN_VAR="${P}_HIDDEN"; AUG_VAR="${P}_AUG"
        LR_VAR="${P}_LR"; WD_VAR="${P}_WD"; BATCH_VAR="${P}_BATCH"; SCHED_VAR="${P}_SCHEDULER"

        MISSING=$(preflight_missing_files "${RUN_DIR}" "${SPLITS_DIR}" "${F}" "${!INPUT_VAR}" "${!AUG_VAR}")
        if [ -n "${MISSING}" ]; then
            echo "[${N}/${TOTAL}] [${TASK}/${GROUP_TAG}/${RUN_SUFFIX}] MISSING INPUT FILE(S), skipping:"
            echo "${MISSING}" | sed 's/^/    /'
            continue
        fi

        CMD=(python scripts/train_head.py
            --run-dir           "${RUN_DIR}"
            --byol-subdir-name  "${BYOL_SUBDIR_NAME}"
            --splits-dir        "${SPLITS_DIR}"
            --label-set         "${LABEL_SET}"
            --split-mode        final
            --f                 "${F}"
            --input             "${!INPUT_VAR}"
            --hidden            "${!HIDDEN_VAR}"
            --aug               "${!AUG_VAR}"
            --lr                "${!LR_VAR}"
            --wd                "${!WD_VAR}"
            --batch-size        "${!BATCH_VAR}"
            --scheduler         "${!SCHED_VAR}"
            --seed              "${SEED}"
            --out-dir           "${OUT_DIR}"
            --eval-test
            --save-checkpoint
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
