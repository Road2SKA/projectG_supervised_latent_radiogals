#!/bin/bash
# submit_seed_noise_fold0.sh -- submits the seed-variance replicate chain
# for the fold-0 transductive-vs-inductive comparison
# (outputs/logs/inductive/06_comparison.md): trains 2 NEW backbone
# training-seed replicates (default SEEDS="3 4" -- training_seed_2 is
# already-done replicate 1, never resubmitted) for BOTH pipelines, at
# w_sup in {0.0, 0.1} / f=1 / fold 0 only, then recalibrates + extracts,
# then trains the production classifiers (heads + knn/rf) on each new
# backbone, then summarises all 3 replicates x both pipelines into
# outputs/logs/seed_noise/seed_noise.md. Modelled directly on
# jobs/byol_hyperparameter_tuning/submit_inductive_fold0_chain.sh's own
# --from-stage/--after/--skip-stages/DRY_RUN pattern.
#
# THIS SCRIPT HAS NOT BEEN RUN.
#
# Every stage runs ONCE PER PIPELINE (transductive, inductive) except the
# final summarise stage, which runs once and reads both pipelines' output.
# Dependency shape:
#   1 (final backbones: labelfix sw0.1 + sw0, both pipelines)
#   -> 2 (recalibrate + byol_preciseBN extraction, both pipelines)
#   -> 3 (prod heads + prod knn_rf, both pipelines)
#   -> 4 (summarise -- single job, depends on ALL of stage 3)
#
# Output roots: every job in this chain is submitted with
# SEED_NOISE_ROOT=outputs/seed_noise/<pipeline> (export=ALL), which the
# job scripts use to redirect final_byol/final_classifiers writes under
# outputs/seed_noise/<pipeline>/ instead of the real outputs/final_byol,
# outputs/final_classifiers, outputs/inductive/final_byol, outputs/
# inductive/final_classifiers trees -- nothing in those trees is ever
# touched by this chain. With SEED_NOISE_ROOT unset, every job script in
# this chain reduces to its pre-existing byte-identical behavior (see
# tests/test_seed_noise_jobs_dry_run.py) -- this chain script always sets
# it, so that invariant is exercised only by the test suite, never by this
# script itself.
#
# SEEDS (default "3 4"): the NEW training-seed replicates to submit this
# invocation. training_seed_2 (replicate 1) is already done (both
# pipelines, both w_sup values) and is NEVER resubmitted by this script --
# scripts/summarise_seed_noise.py reads it straight from the existing
# outputs/final_classifiers / outputs/inductive/final_classifiers trees.
#
# Classifier seed: EQUALS the backbone training seed for every replicate
# this chain submits (jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh /
# sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh's own SEED_NOISE_ROOT-gated
# SEED="${TRAINING_SEED}" logic) -- not the independent classifier seed
# (1) replicate 1 used, since replicate 1 is reused as-is, unmodified.
#
# Logs: every stage's --output/--error is overridden at submission time to
# outputs/logs/seed_noise/<pipeline>/<NN_stage_name>/ (created by this
# script via mkdir -p before any sbatch call -- sbatch does not create
# missing --output/--error directories, see CLAUDE.md).
#
# --from-stage N (default 1): only submits stages >= N (see
# submit_inductive_fold0_chain.sh's header for the full semantics --
# identical here, just mapped onto this chain's 4 stages instead of 11).
# --after JOBID (optional): the job this invocation's FIRST submitted
# stage depends on.
# --skip-stages N,M,... (optional): stages already known-complete, not
# resubmitted even if --from-stage would otherwise include them.
#
# DRY_RUN=1: print every sbatch invocation this script would make (stage,
# pipeline, full argv, resolved dependency string) and submit NOTHING --
# not one real call reaches `sbatch`. This script must never be run
# directly regardless of DRY_RUN (see submit_inductive_fold0_chain.sh's own
# 2026-12-16 incident note) -- this gate exists for the test suite
# (sbatch stubbed via PATH) and for a human to sanity-check the planned
# sbatch argv before handing the real command to the user to run
# themselves.
#
# Usage:
#   bash jobs/seed_noise/submit_seed_noise_fold0.sh [--from-stage N] [--after JOBID] [--skip-stages N,M,...]
#   DRY_RUN=1 bash jobs/seed_noise/submit_seed_noise_fold0.sh [same flags] -- prints, submits nothing
#   SEEDS="3 4 5" bash jobs/seed_noise/submit_seed_noise_fold0.sh -- override the replicate seeds

set -euo pipefail

# CHAIN's own dry-run switch -- captured and unset immediately, same reason
# as submit_inductive_fold0_chain.sh's CHAIN_DRY_RUN: never forwarded into
# a submitted job's environment via --export=ALL below.
CHAIN_DRY_RUN="${DRY_RUN:-0}"
unset DRY_RUN

SUPLAT_REPO_ROOT=/users/mbredber/p3_SUPLAT
SUPLAT_PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
cd "${SUPLAT_REPO_ROOT}"
source .venv/bin/activate
export SUPLAT_REPO_ROOT SUPLAT_PERSIST_DIR

FOLDS="0"   # this chain is fold-0 only, by design -- not configurable here
SEEDS="${SEEDS:-3 4}"
read -ra SEEDS_ARR <<< "${SEEDS}"
N_SEEDS=${#SEEDS_ARR[@]}
N_FOLDS=1

FROM_STAGE=1
AFTER_JOBID=""
declare -A SKIP_STAGE
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-stage)  FROM_STAGE="$2"; shift 2 ;;
        --after)       AFTER_JOBID="$2"; shift 2 ;;
        --skip-stages)
            IFS=',' read -ra _skip_ids <<< "$2"
            for _id in "${_skip_ids[@]}"; do SKIP_STAGE[${_id}]=1; done
            shift 2 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

should_run() {
    [ "${FROM_STAGE}" -le "$1" ] && [ -z "${SKIP_STAGE[$1]:-}" ]
}

PIPELINES=(transductive inductive)
declare -A PIPELINE_INDUCTIVE=( [transductive]=0 [inductive]=1 )
declare -A PIPELINE_ROOT=(
    [transductive]="outputs/seed_noise/transductive"
    [inductive]="outputs/seed_noise/inductive"
)

LOG_BASE="outputs/logs/seed_noise"
declare -A STAGE_DIR_NAME=(
    [1]="01_final_backbones" [2]="02_recalibrate" [3]="03_prod" [4]="04_summarise"
)
for p in "${PIPELINES[@]}"; do
    for s in 1 2 3; do
        mkdir -p "${LOG_BASE}/${p}/${STAGE_DIR_NAME[$s]}"
    done
done
mkdir -p "${LOG_BASE}/${STAGE_DIR_NAME[4]}"

# ── data_splits symlink for each pipeline's SEED_NOISE_ROOT -- see
#    lib_data_splits_symlink.sh's own header for the why. ──────────────────
source "$(dirname "${BASH_SOURCE[0]}")/lib_data_splits_symlink.sh"
for p in "${PIPELINES[@]}"; do
    ensure_data_splits_symlink "${PIPELINE_ROOT[$p]}"
done

ARR_LOGS() { echo --output="${LOG_BASE}/$1/${STAGE_DIR_NAME[$2]}/%x-%A_%a.out" --error="${LOG_BASE}/$1/${STAGE_DIR_NAME[$2]}/%x-%A_%a.err"; }
ONE_LOGS() { echo --output="${LOG_BASE}/$1/${STAGE_DIR_NAME[$2]}/%x-%j.out"   --error="${LOG_BASE}/$1/${STAGE_DIR_NAME[$2]}/%x-%j.err"; }
ONE_LOGS_SHARED() { echo --output="${LOG_BASE}/${STAGE_DIR_NAME[$1]}/%x-%j.out" --error="${LOG_BASE}/${STAGE_DIR_NAME[$1]}/%x-%j.err"; }

IS_FIRST_SUBMITTED=1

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

submit() {
    local label="$1"; shift
    if [ "${CHAIN_DRY_RUN}" = "1" ]; then
        echo "[DRY_RUN] sbatch --parsable $*" >&2
        echo "DRYRUN_${label}"
    else
        sbatch --parsable "$@"
    fi
}

declare -A JOB1_LABELFIX JOB1_SW0 JOB2 JOB3_HEADS JOB3_KNNRF
JOB4=""

# ── Stage 1: final backbones (labelfix sw0.1 + sw0 sw0.0), both pipelines,
#    N_SEEDS tasks each (fold 0 only). ─────────────────────────────────────
if should_run 1; then
    for p in "${PIPELINES[@]}"; do
        DEP=$(build_dep)
        COMMON_EXPORT="ALL,INDUCTIVE=${PIPELINE_INDUCTIVE[$p]},FOLDS=${FOLDS},SEEDS=${SEEDS},SEED_NOISE_ROOT=${PIPELINE_ROOT[$p]}"
        JOB1_LABELFIX[$p]=$(submit "JOB1_LABELFIX_${p}" --array=0-$(( N_SEEDS * N_FOLDS - 1 )) \
            --time=01:00:00 --export="${COMMON_EXPORT}" $(ARR_LOGS "${p}" 1) ${DEP} \
            jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh)
        JOB1_SW0[$p]=$(submit "JOB1_SW0_${p}" --array=0-$(( N_SEEDS * N_FOLDS - 1 )) \
            --time=01:00:00 --export="${COMMON_EXPORT}" $(ARR_LOGS "${p}" 1) ${DEP} \
            jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh)
        IS_FIRST_SUBMITTED=0
    done
fi

# ── Stage 2: recalibrate + byol_preciseBN extraction, both pipelines, 2
#    backbones x N_SEEDS tasks each (fold 0 only). ─────────────────────────
if should_run 2; then
    for p in "${PIPELINES[@]}"; do
        DEP=$(build_dep "${JOB1_LABELFIX[$p]:-}" "${JOB1_SW0[$p]:-}")
        COMMON_EXPORT="ALL,INDUCTIVE=${PIPELINE_INDUCTIVE[$p]},FOLDS=${FOLDS},SEEDS=${SEEDS},SEED_NOISE_ROOT=${PIPELINE_ROOT[$p]}"
        JOB2[$p]=$(submit "JOB2_${p}" --array=0-$(( 2 * N_SEEDS * N_FOLDS - 1 )) \
            --time=00:30:00 --export="${COMMON_EXPORT}" $(ARR_LOGS "${p}" 2) ${DEP} \
            jobs/byol_hyperparameter_tuning/sbatch_recalibrate_final_backbones_nested_seed2.sh)
        IS_FIRST_SUBMITTED=0
    done
fi

# ── Stage 3: production classifiers (heads + knn/rf), both pipelines,
#    N_SEEDS tasks each (fold 0 only; each task loops both w_sup values and
#    every head/knn/rf group internally -- see those scripts' own TASKS/
#    SWS enumeration, unchanged). ──────────────────────────────────────────
if should_run 3; then
    for p in "${PIPELINES[@]}"; do
        DEP=$(build_dep "${JOB2[$p]:-}")
        COMMON_EXPORT="ALL,INDUCTIVE=${PIPELINE_INDUCTIVE[$p]},FOLDS=${FOLDS},SEEDS=${SEEDS},SEED_NOISE_ROOT=${PIPELINE_ROOT[$p]}"
        JOB3_HEADS[$p]=$(submit "JOB3_HEADS_${p}" --array=0-$(( N_SEEDS * N_FOLDS - 1 )) \
            --time=01:00:00 --export="${COMMON_EXPORT}" $(ARR_LOGS "${p}" 3) ${DEP} \
            jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh)
        JOB3_KNNRF[$p]=$(submit "JOB3_KNNRF_${p}" --array=0-$(( N_SEEDS * N_FOLDS - 1 )) \
            --time=00:30:00 --export="${COMMON_EXPORT}" $(ARR_LOGS "${p}" 3) ${DEP} \
            jobs/sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh)
        IS_FIRST_SUBMITTED=0
    done
fi

# ── Stage 4: summarise -- single job, depends on ALL stage-3 jobs across
#    BOTH pipelines (reads both trees together). ───────────────────────────
if should_run 4; then
    ALL_STAGE3_IDS=()
    for p in "${PIPELINES[@]}"; do
        ALL_STAGE3_IDS+=("${JOB3_HEADS[$p]:-}" "${JOB3_KNNRF[$p]:-}")
    done
    DEP=$(build_dep "${ALL_STAGE3_IDS[@]}")
    # SEEDS here is "2 ${SEEDS}" -- the baseline replicate PLUS this chain's
    # new ones -- NOT the bare ${SEEDS} stage 1-3 use. summarise_seed_noise.py's
    # --seeds controls which replicates it reads at all; reusing the bare
    # chain SEEDS would silently drop training_seed_2 from every n_trans/
    # n_ind count (see outputs/logs/seed_noise/seed_noise.md 2026-12-18
    # incident -- reported n=2 everywhere because this line did exactly that).
    JOB4=$(submit JOB4 --export=ALL,SEEDS="2 ${SEEDS}" $(ONE_LOGS_SHARED 4) ${DEP} \
        jobs/seed_noise/sbatch_summarise_seed_noise.sh)
    IS_FIRST_SUBMITTED=0
fi

echo
echo "Submitted job IDs (SEEDS=${SEEDS}, FROM_STAGE=${FROM_STAGE}, AFTER=${AFTER_JOBID:-<none>}):"
for p in "${PIPELINES[@]}"; do
    echo "  [${p}] 1 final backbones  = ${JOB1_LABELFIX[$p]:-<skipped>} (labelfix) / ${JOB1_SW0[$p]:-<skipped>} (sw0)"
    echo "  [${p}] 2 recalibrate      = ${JOB2[$p]:-<skipped>}"
    echo "  [${p}] 3 prod heads/knnrf = ${JOB3_HEADS[$p]:-<skipped>} / ${JOB3_KNNRF[$p]:-<skipped>}"
done
echo "  4 summarise (both pipelines) = ${JOB4:-<skipped>}"
echo
echo "See outputs/logs/seed_noise/seed_noise.md once stage 4 completes."
