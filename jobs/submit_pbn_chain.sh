#!/bin/bash
# submit_pbn_chain.sh -- submits the full precise-BN nested-CV pipeline
# (recalibration -> tuning grids/selection -> production) as one chain of
# sbatch jobs with --dependency=afterok, so nothing starts before its
# inputs have actually succeeded.
#
# Dependency shape:
#   recal_indep -> { recal_dep, grid_heads, grid_knnrf }
#   { grid_heads, grid_knnrf } -> select
#   { recal_indep, recal_dep, select } -> { prod_heads, prod_knnrf }
#
# recal_indep/recal_dep split (jobs/byol_hyperparameter_tuning/
# sbatch_recalibrate_bn_nested_v1.sh's own header comment): "independent" =
# the 75 backbones with no intra-array ordering requirement (65 _labelfix +
# 5 sw0/f1 + 5 tuningview); "dependent" = the 20 sw0/f<1 backbones that
# each need their OWN fold's sw0/f1 backbone (part of "independent")
# recalibrated first. Submitting recal_dep with
# --dependency=afterok:<recal_indep job id> means zero planned failures,
# unlike submitting the full --array=0-94 in one go.
#
# Supervised production results are copied (not symlinked -- see
# scripts/reuse_supervised_pbn.py's docstring) from
# production_nested_seed2/ with no dependency on anything else, since
# Supervised never reads BYOL embeddings.
#
# The three lightweight CPU-only reporting steps (merge_rankme_csv.py,
# compare_pbn_selection.py, the final audit) are NOT submitted as part of
# this chain -- this script prints the exact commands at the end, each
# labelled with the job ID(s) it must wait for, for you to run by hand on
# the login node once those jobs finish.
#
# Usage:
#   bash jobs/submit_pbn_chain.sh

set -euo pipefail

PROJECT_DIR=/users/mbredber/p3_SUPLAT
PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT
cd "${PROJECT_DIR}"
source .venv/bin/activate
export PERSIST_DIR

# ── log dirs (sbatch won't create these itself) ────────────────────────────
mkdir -p outputs/logs/nested_v1/preciseBN
mkdir -p outputs/logs/nested_v1/grid_heads_pbn
mkdir -p outputs/logs/nested_v1/grid_knn_rf_pbn
mkdir -p outputs/logs/nested_v1/select_pbn
mkdir -p outputs/logs/nested_v1/prod_heads_pbn
mkdir -p outputs/logs/nested_v1/prod_knn_rf_pbn

# ── Supervised: no BYOL dependency at all, instant copy, not a job ─────────
python scripts/reuse_supervised_pbn.py \
    --old-prod-dir "${PERSIST_DIR}/outputs/production_nested_seed2" \
    --new-prod-dir "${PERSIST_DIR}/outputs/production_nested_seed2_pbn"

# ── sanity check: every tuningview_fold<i> index must be in the
#    "independent" list -- grid_heads/grid_knnrf below only wait on
#    recal_indep, so if this ever doesn't hold, those grids would silently
#    run against a NOT-yet-recalibrated tuning backbone. ───────────────────
INDEP=$(python scripts/list_preciseBN_backbones.py --indices independent)
DEP=$(python scripts/list_preciseBN_backbones.py --indices dependent)

TUNINGVIEW_IDX=$(python scripts/list_preciseBN_backbones.py | awk -F'\t' '$1 ~ /^tuningview_/ {print NR-1}')
N_TUNINGVIEW=$(echo "${TUNINGVIEW_IDX}" | grep -c . || true)
if [ "${N_TUNINGVIEW}" -ne 5 ]; then
    echo "ERROR: expected exactly 5 tuningview_* entries, found ${N_TUNINGVIEW} -- aborting, nothing submitted." >&2
    exit 1
fi
for idx in ${TUNINGVIEW_IDX}; do
    if ! echo ",${INDEP}," | grep -q ",${idx},"; then
        echo "ERROR: tuningview index ${idx} is NOT in the independent index list -- aborting, nothing submitted." >&2
        echo "  independent list was: ${INDEP}" >&2
        exit 1
    fi
done
echo "OK: all 5 tuningview indices (${TUNINGVIEW_IDX}) confirmed in the independent list."

# ── Stage 1a: 75 independent backbones, zero expected failures ────────────
JOB_RECAL_INDEP=$(sbatch --parsable --array="${INDEP}" \
    jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh)

# ── Stage 1b: 20 dependent sw0/f<1 backbones -- waits for 1a to fully succeed ──
JOB_RECAL_DEP=$(sbatch --parsable --dependency=afterok:${JOB_RECAL_INDEP} --array="${DEP}" \
    jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh)

# ── Stage 2: grids on the 5 recalibrated tuning backbones -- only needs 1a ──
JOB_GRID_HEADS=$(sbatch --parsable --dependency=afterok:${JOB_RECAL_INDEP} \
    jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh)
JOB_GRID_KNNRF=$(sbatch --parsable --dependency=afterok:${JOB_RECAL_INDEP} \
    jobs/sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh)

# ── selection over both pbn grids ───────────────────────────────────────────
JOB_SELECT=$(sbatch --parsable --dependency=afterok:${JOB_GRID_HEADS}:${JOB_GRID_KNNRF} \
    jobs/byol_hyperparameter_tuning/sbatch_select_pbn_nested_seed2.sh)

# ── Stage 3: production -- needs ALL 95 backbones recalibrated + selection ──
JOB_PROD_HEADS=$(sbatch --parsable --dependency=afterok:${JOB_RECAL_INDEP}:${JOB_RECAL_DEP}:${JOB_SELECT} \
    jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh)
JOB_PROD_KNNRF=$(sbatch --parsable --dependency=afterok:${JOB_RECAL_INDEP}:${JOB_RECAL_DEP}:${JOB_SELECT} \
    jobs/sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh)

echo
echo "Submitted job IDs:"
echo "  recal_indep = ${JOB_RECAL_INDEP}"
echo "  recal_dep   = ${JOB_RECAL_DEP}"
echo "  grid_heads  = ${JOB_GRID_HEADS}"
echo "  grid_knnrf  = ${JOB_GRID_KNNRF}"
echo "  select      = ${JOB_SELECT}"
echo "  prod_heads  = ${JOB_PROD_HEADS}"
echo "  prod_knnrf  = ${JOB_PROD_KNNRF}"

echo
echo "===================================================================="
echo "Run these by hand on the login node once their listed job(s) finish:"
echo "===================================================================="
echo
echo "# after recal_indep (${JOB_RECAL_INDEP}) AND recal_dep (${JOB_RECAL_DEP}):"
echo "python scripts/merge_rankme_csv.py --rows-dir outputs/logs/nested_v1/preciseBN/rankme_rows --out-csv outputs/logs/nested_v1/preciseBN/rankme_summary.csv"
echo
echo "# after select (${JOB_SELECT}):"
echo "python scripts/compare_pbn_selection.py --old-dir outputs/grids_nested_seed2 --new-dir outputs/grids_nested_seed2_pbn --out-csv outputs/logs/nested_v1/select_pbn/pbn_selection_diff.csv"
echo
echo "# after prod_heads (${JOB_PROD_HEADS}) AND prod_knnrf (${JOB_PROD_KNNRF}):"
echo "python scripts/check_nested_production.py --prod-dir ${PERSIST_DIR}/outputs/production_nested_seed2_pbn --check all --expected-byol-subdir byol_preciseBN"
echo "PERSIST_DIR=${PERSIST_DIR} python scripts/summarise_production_seed2.py --prod-dir production_nested_seed2_pbn --layout nested"
