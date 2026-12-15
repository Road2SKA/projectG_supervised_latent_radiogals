#!/bin/bash
# submit_inductive_fold0_chain.sh -- submits the full inductive-mode
# fold-0 pipeline (outputs/logs/inductive/00_audit.md, 01_pbn_provenance.md,
# 02_run_order.md) as one chain of sbatch jobs with --dependency=afterok,
# so nothing starts before its inputs have actually succeeded. Modelled
# directly on jobs/_archive/submit_pbn_chain.sh's own pattern.
#
# THIS SCRIPT HAS NOT BEEN RUN. Review outputs/logs/inductive/02_run_order.md
# first -- it explains every stage, expected output, and the check to run
# after each one (scripts/check_inductive_stage.py /
# jobs/inductive_checks/sbatch_check_inductive_stage.sh).
#
# --from-stage N (default 1): only submits stages >= N -- e.g.
# `--from-stage 1` with no other args submits JUST stage 1 (nothing
# chains after it); inspect its output/checks_stage1.md, then resubmit
# with `--from-stage 2 --after <stage-1 job id>` to submit stages 2-11 as
# one chain, bootstrapped off that one external dependency. Every stage
# >= N that is ACTUALLY submitted this invocation still chains normally
# against whichever OTHER stage(s) >= N were also submitted this
# invocation (e.g. --from-stage 2 still makes stage 3 depend on stage 2,
# not on --after) -- --after only ever seeds the FIRST stage this
# invocation actually submits. At a branch-join stage (10, which depends
# on BOTH branch A's stage 7 and branch B's stage 9): if only one branch
# is being resubmitted this invocation (e.g. --from-stage 8, which skips
# branch A entirely), stage 10 depends on whichever of {7, 9} was
# resubmitted -- NOT also on the skipped branch, which this script trusts
# already succeeded in an earlier invocation. Resuming AT the join stage
# itself (--from-stage 10) needs --after to already encode both
# prerequisites (chain them externally first, e.g. via your own
# `sbatch --dependency=afterok:<job7>:<job9> --begin=now ...` no-op, or
# just pass the later of the two job ids and trust the earlier one
# already finished).
#
# --after JOBID (optional): the job this invocation's FIRST submitted
# stage depends on. Omit for a from-scratch `--from-stage 1` run (no
# prior job to depend on).
#
# Dependency shape (see 02_run_order.md's ASCII graph):
#   1 (grid train) -> 2 (grid extract) -> 3 (score) -> 4 (select_v1)
#   4 -> { branch A: 5 (grid pBN) -> 6 (grid classifiers) -> 7 (select_pbn),
#          branch B: 8 (final backbones) -> 9 (final pBN) }
#   { 7, 9 } -> 10 (prod heads + prod knn_rf) -> 11 (summarise)
#
# Logs: every stage's --output/--error is overridden at submission time
# (NOT in the job scripts' own #SBATCH headers, which stay byte-identical
# for INDUCTIVE=0) to outputs/logs/inductive/<NN_stage_name>/ instead of
# outputs/logs/nested_v1/ or the bare outputs/logs/ the scripts' own
# headers point at.
#
# Usage:
#   bash jobs/byol_hyperparameter_tuning/submit_inductive_fold0_chain.sh [--from-stage N] [--after JOBID]

set -euo pipefail

PROJECT_DIR=/users/mbredber/p3_SUPLAT
PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
cd "${PROJECT_DIR}"
source .venv/bin/activate
export PERSIST_DIR

FOLD="${FOLD:-0}"
FOLDS="${FOLD}"
N_CONFIGS=16   # 16 VICReg-ON configs
N_FOLDS=1      # one fold (FOLD) -- see header comment to run more

FROM_STAGE=1
AFTER_JOBID=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-stage) FROM_STAGE="$2"; shift 2 ;;
        --after)      AFTER_JOBID="$2"; shift 2 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ── per-stage log directories (override, NOT the job scripts' own
#    #SBATCH --output/--error -- see header comment). ─────────────────────
LOG_BASE="outputs/logs/inductive"
declare -A STAGE_DIR=(
    [1]="${LOG_BASE}/01_grid"            [2]="${LOG_BASE}/02_extract"
    [3]="${LOG_BASE}/03_score"           [4]="${LOG_BASE}/04_select_v1"
    [5]="${LOG_BASE}/05_grid_pbn"        [6]="${LOG_BASE}/06_grid_classifiers"
    [7]="${LOG_BASE}/07_select_pbn"      [8]="${LOG_BASE}/08_final_backbones"
    [9]="${LOG_BASE}/09_final_pbn"       [10]="${LOG_BASE}/10_prod"
    [11]="${LOG_BASE}/11_summarise"
)
mkdir -p "${STAGE_DIR[1]}" "${STAGE_DIR[2]}" "${STAGE_DIR[3]}" "${STAGE_DIR[4]}" \
         "${STAGE_DIR[5]}" "${STAGE_DIR[6]}" "${STAGE_DIR[7]}" "${STAGE_DIR[8]}" \
         "${STAGE_DIR[9]}" "${STAGE_DIR[10]}" "${STAGE_DIR[11]}"

# array-job and single-job --output/--error patterns, same %x/%A/%a/%j
# tokens the job scripts' own headers already use, just a different dir.
ARR_LOGS() { echo --output="${STAGE_DIR[$1]}/%x-%A_%a.out" --error="${STAGE_DIR[$1]}/%x-%A_%a.err"; }
ONE_LOGS() { echo --output="${STAGE_DIR[$1]}/%x-%j.out"   --error="${STAGE_DIR[$1]}/%x-%j.err"; }

# ── outputs/inductive/data_splits -> ../data_splits must already exist
#    (created once, not per-run -- see outputs/logs/inductive/00_audit.md). ─
if [ ! -L outputs/inductive/data_splits ]; then
    echo "ERROR: outputs/inductive/data_splits symlink is missing -- create it first:" >&2
    echo "  ln -s ../data_splits outputs/inductive/data_splits" >&2
    exit 1
fi

IS_FIRST_SUBMITTED=1

# join non-empty job-id args with ':'; if none are non-empty, fall back to
# --after (only for this invocation's first submitted stage).
build_dep() {
    local ids=()
    for id in "$@"; do
        [ -n "${id}" ] && ids+=("${id}")
    done
    if [ "${#ids[@]}" -gt 0 ]; then
        local joined
        joined=$(IFS=:; echo "${ids[*]}")
        echo "--dependency=afterok:${joined}"
    elif [ "${IS_FIRST_SUBMITTED}" = "1" ] && [ -n "${AFTER_JOBID}" ]; then
        echo "--dependency=afterok:${AFTER_JOBID}"
    else
        echo ""
    fi
}

JOB1="" JOB2="" JOB3="" JOB4="" JOB5="" JOB6_HEADS="" JOB6_KNNRF="" JOB7=""
JOB8_LABELFIX="" JOB8_SW0="" JOB9="" JOB10_HEADS="" JOB10_KNNRF="" JOB11=""

# ── Stage 1: LI-BYOL grid training, 16 configs x N_FOLDS folds ────────────
if [ "${FROM_STAGE}" -le 1 ]; then
    DEP=$(build_dep)
    JOB1=$(sbatch --parsable --array=0-$(( N_CONFIGS * N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 1) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_hpsweep_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Stage 2: grid extraction -- same array shape as stage 1 ───────────────
if [ "${FROM_STAGE}" -le 2 ]; then
    DEP=$(build_dep "${JOB1}")
    JOB2=$(sbatch --parsable --array=0-$(( N_CONFIGS * N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 2) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_extract_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Stage 3: score the grid (--no-reuse) ───────────────────────────────────
if [ "${FROM_STAGE}" -le 3 ]; then
    DEP=$(build_dep "${JOB2}")
    JOB3=$(sbatch --parsable --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ONE_LOGS 3) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_score_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Stage 4: select the v1-restricted winner ───────────────────────────────
if [ "${FROM_STAGE}" -le 4 ]; then
    DEP=$(build_dep "${JOB3}")
    JOB4=$(sbatch --parsable --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ONE_LOGS 4) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_select_v1_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Branch A: grid-backbone precise-BN -> grid classifiers -> select_pbn ──
if [ "${FROM_STAGE}" -le 5 ]; then
    DEP=$(build_dep "${JOB4}")
    JOB5=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 5) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_recalibrate_grid_backbone_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

if [ "${FROM_STAGE}" -le 6 ]; then
    DEP=$(build_dep "${JOB5}")
    JOB6_HEADS=$(sbatch --parsable --array=0-7 \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 6) ${DEP} \
        jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh)
    JOB6_KNNRF=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 6) ${DEP} \
        jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh)
    IS_FIRST_SUBMITTED=0
fi

if [ "${FROM_STAGE}" -le 7 ]; then
    DEP=$(build_dep "${JOB6_HEADS}" "${JOB6_KNNRF}")
    JOB7=$(sbatch --parsable --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ONE_LOGS 7) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_select_pbn_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Branch B: final backbones -> final-backbone precise-BN ────────────────
if [ "${FROM_STAGE}" -le 8 ]; then
    DEP=$(build_dep "${JOB4}")
    JOB8_LABELFIX=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 8) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh)
    JOB8_SW0=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 8) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh)
    IS_FIRST_SUBMITTED=0
fi

if [ "${FROM_STAGE}" -le 9 ]; then
    DEP=$(build_dep "${JOB8_LABELFIX}" "${JOB8_SW0}")
    JOB9=$(sbatch --parsable --array=0-$(( 2 * N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 9) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_recalibrate_final_backbones_nested_seed2.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Stage 10: production classifiers -- join point, needs branch A (7) AND
#    branch B (9) (or whichever of those this invocation actually
#    submitted -- see header comment on resuming at/after a join stage) ──
if [ "${FROM_STAGE}" -le 10 ]; then
    DEP=$(build_dep "${JOB7}" "${JOB9}")
    JOB10_HEADS=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 10) ${DEP} \
        jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh)
    JOB10_KNNRF=$(sbatch --parsable --array=0-$(( N_FOLDS - 1 )) \
        --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ARR_LOGS 10) ${DEP} \
        jobs/sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh)
    IS_FIRST_SUBMITTED=0
fi

# ── Stage 11: summarise ────────────────────────────────────────────────────
if [ "${FROM_STAGE}" -le 11 ]; then
    DEP=$(build_dep "${JOB10_HEADS}" "${JOB10_KNNRF}")
    JOB11=$(sbatch --parsable --export=ALL,INDUCTIVE=1,FOLDS="${FOLDS}" $(ONE_LOGS 11) ${DEP} \
        jobs/byol_hyperparameter_tuning/sbatch_summarise_final_classifiers_nested.sh)
    IS_FIRST_SUBMITTED=0
fi

echo
echo "Submitted job IDs (FOLD=${FOLD}, FROM_STAGE=${FROM_STAGE}, AFTER=${AFTER_JOBID:-<none>}):"
echo "  1  grid train          = ${JOB1:-<skipped>}"
echo "  2  grid extract        = ${JOB2:-<skipped>}"
echo "  3  score (--no-reuse)  = ${JOB3:-<skipped>}"
echo "  4  select_v1           = ${JOB4:-<skipped>}"
echo "  5  grid-backbone pBN   = ${JOB5:-<skipped>}"
echo "  6  grid heads/knn_rf   = ${JOB6_HEADS:-<skipped>} / ${JOB6_KNNRF:-<skipped>}"
echo "  7  select_pbn          = ${JOB7:-<skipped>}"
echo "  8  final backbones     = ${JOB8_LABELFIX:-<skipped>} (labelfix) / ${JOB8_SW0:-<skipped>} (sw0)"
echo "  9  final-backbone pBN  = ${JOB9:-<skipped>}"
echo "  10 prod heads/knn_rf   = ${JOB10_HEADS:-<skipped>} / ${JOB10_KNNRF:-<skipped>}"
echo "  11 summarise           = ${JOB11:-<skipped>}"
echo
echo "See outputs/logs/inductive/02_run_order.md for the check to run after each stage"
echo "(STAGE=<N> sbatch jobs/inductive_checks/sbatch_check_inductive_stage.sh)."
