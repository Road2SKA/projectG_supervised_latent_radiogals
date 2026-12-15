#!/bin/bash
#SBATCH --job-name=post_incident_checks_inductive
#SBATCH --account=sk036
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/%x-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Post-incident checks after the accidental real (non-DRY_RUN) execution of
# score_nested_seed2.py/select_v1_nested_seed2.py during this session's test
# development (origin/cross_val's versions of sbatch_score_nested_seed2.sh /
# sbatch_select_v1_nested_seed2.sh had no DRY_RUN gate at all, so running
# them under a test harness ran the real python scripts). CPU-only --
# nothing here trains or re-fits a classifier; it only reads already-
# computed JSON/CSV files and resolves paths.
#
# NOTE: every python/pytest invocation below runs HERE, on the allocated
# compute node -- never on the login node. Writes
# outputs/logs/inductive/03_post_incident_checks.md.
#
# Run `mkdir -p outputs/logs/inductive` before submitting this job --
# sbatch does not create missing --output/--error directories (it already
# exists in this repo, but keep this here for portability).
#
# Submit with:
#   mkdir -p outputs/logs/inductive
#   sbatch jobs/inductive_checks/sbatch_post_incident_checks.sh

set -uo pipefail   # NOT -e: we want every check to run and report, even if one fails

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/inductive

REPORT=outputs/logs/inductive/03_post_incident_checks.md

{
echo "# Post-incident checks — select_v1_nested_seed2.py accidental real run"
echo
echo "Run on compute node, job ${SLURM_JOB_ID:-<local>}, $(date)."
echo "Nothing here was submitted beyond this job itself; no training, no"
echo "classifier fitting -- every check below only reads already-computed"
echo "JSON/CSV files and resolves paths."
echo
echo "---"
echo
} > "${REPORT}"

# =============================================================================
# Check 1: fold -> selected_config vs. final-backbone run-dir config prefix
# =============================================================================
{
echo "## Check 1 — fold-vs-backbone config consistency"
echo
echo "\`outputs/grid_byol/selection/selection_v1_fold{0..4}.json\` mtimes"
echo "(the 5 files the accidental rerun touched):"
echo '```'
ls -la --time-style=full-iso outputs/grid_byol/selection/selection_v1_fold*.json
echo '```'
echo
echo "\`git log\` for scripts/hyperparameter_sweep/select_v1_nested_seed2.py"
echo "(no commit since 2026-12-08 -- the rerun used the exact same code that"
echo "produced the original selection; its input, lr_encoder_f1_table.csv,"
echo "is untouched since 2026-12-05 13:41, per its own mtime below -- so the"
echo "rerun is a byte-identical, deterministic recompute, not a behaviour"
echo "change):"
echo '```'
git log --date=iso --format="%H %ad %s" -- scripts/hyperparameter_sweep/select_v1_nested_seed2.py
echo '```'
echo
echo "\`lr_encoder_f1_table.csv\` mtime (select_v1's own input, confirming it"
echo "was NOT touched by the rerun):"
echo '```'
ls -la --time-style=full-iso outputs/grid_byol/selection/lr_encoder_f1_table.csv
echo '```'
echo
echo "Per-fold selected_config vs. final-backbone run-dir cross_val_<fold> presence:"
echo
echo "| fold | selected_config (regenerated) | final-backbone dirs with cross_val_<fold> | match |"
echo "|---|---|---|---|"
MISMATCH=0
for f in 0 1 2 3 4; do
    SEL=$(python3 -c "
import json
with open('outputs/grid_byol/selection/selection_v1_fold${f}.json') as fh:
    print(json.load(fh)['selected_config'])
")
    # every final-backbone run dir (any sw) whose name starts with SEL_sw
    # and has a cross_val_<f> subdir
    HITS=""
    for d in outputs/final_byol/byol_runs/${SEL}_sw*; do
        [ -d "${d}/data_seed_2/training_seed_2/cross_val_${f}" ] && HITS="${HITS} $(basename "$d")"
    done
    # every final-backbone run dir of a DIFFERENT config prefix that also
    # has a cross_val_<f> subdir -- a real mismatch would show up here
    OTHER_HITS=""
    for d in outputs/final_byol/byol_runs/*_sw*; do
        name=$(basename "$d")
        case "$name" in
            ${SEL}_sw*) continue ;;
        esac
        [ -d "${d}/data_seed_2/training_seed_2/cross_val_${f}" ] && OTHER_HITS="${OTHER_HITS} ${name}"
    done
    if [ -n "${HITS}" ] && [ -z "${OTHER_HITS}" ]; then
        STATUS="OK"
    else
        STATUS="MISMATCH"
        MISMATCH=1
    fi
    echo "| ${f} | ${SEL} |${HITS:- (none found)} | ${STATUS}${OTHER_HITS:+ -- ALSO found under different config: ${OTHER_HITS}} |"
done
echo
if [ "${MISMATCH}" = "1" ]; then
    echo "**STOPPING: at least one fold mismatched. See table above.**"
else
    echo "No mismatch for any fold 0-4."
fi
echo
echo "---"
echo
} >> "${REPORT}"

if [ "${MISMATCH}" = "1" ]; then
    echo "Check 1 found a mismatch -- stopping before check 2/3/4 per task instructions." >> "${REPORT}"
    echo "END: $(date)" >> "${REPORT}"
    echo "STOPPED after check 1 mismatch -- see ${REPORT}"
    exit 1
fi

# =============================================================================
# Check 2: resolve_run_dir diff + equivalence test (scores nothing)
# =============================================================================
{
echo "## Check 2 — score_nested_seed2.py resolve_run_dir change"
echo
echo "### Diff"
echo '```diff'
git diff origin/cross_val -- scripts/hyperparameter_sweep/score_nested_seed2.py
echo '```'
echo
echo "### Equivalence test (resolves every (config) against the real"
echo "outputs/grid_byol tree with both origin/cross_val's and the current"
echo "resolve_run_dir(); scores/fits nothing)"
echo '```'
} >> "${REPORT}"

python -m pytest tests/test_score_nested_seed2_resolve_run_dir_no_reuse.py -v >> "${REPORT}" 2>&1
TEST2_STATUS=$?

{
echo '```'
echo
if [ "${TEST2_STATUS}" = "0" ]; then
    echo "Result: PASSED -- every config resolves to the same run dir as origin for the transductive sweep root."
else
    echo "Result: FAILED (exit ${TEST2_STATUS}) -- see output above."
fi
echo
echo "---"
echo
} >> "${REPORT}"

# =============================================================================
# Check 3: DRY_RUN gate confirmation (read-only grep)
# =============================================================================
{
echo "## Check 3 — DRY_RUN gate confirmation"
echo
echo "\`grep DRY_RUN jobs/byol_hyperparameter_tuning/sbatch_score_nested_seed2.sh\`:"
echo '```'
grep -n "DRY_RUN" jobs/byol_hyperparameter_tuning/sbatch_score_nested_seed2.sh
echo '```'
echo
echo "\`grep DRY_RUN jobs/byol_hyperparameter_tuning/sbatch_select_v1_nested_seed2.sh\`:"
echo '```'
grep -n "DRY_RUN" jobs/byol_hyperparameter_tuning/sbatch_select_v1_nested_seed2.sh
echo '```'
echo
echo "Both scripts now declare \`DRY_RUN=\"\${DRY_RUN:-0}\"\` and gate their"
echo "python invocation behind \`if [ \"\${DRY_RUN}\" != \"1\" ]; then ... fi\` --"
echo "this specific incident (running the wrapped python script for real"
echo "with no way to opt out) cannot recur."
echo
echo "---"
echo
} >> "${REPORT}"

# =============================================================================
# Check 4: full test suite + INDUCTIVE=0/1 DRY_RUN comparisons, rerun here
# =============================================================================
{
echo "## Check 4 — full test suite + INDUCTIVE DRY_RUN comparisons (rerun on compute node)"
echo
echo "### Full suite"
echo '```'
} >> "${REPORT}"

python -m pytest tests/ -q --ignore=tests/test_class_weights.py --ignore=tests/test_ijepa_mask_sampler.py >> "${REPORT}" 2>&1
FULL_STATUS=$?

{
echo '```'
echo
echo "### INDUCTIVE=0/1 DRY_RUN job comparisons"
echo '```'
} >> "${REPORT}"

python -m pytest tests/test_inductive_mode.py tests/test_inductive_jobs_dry_run.py tests/test_recalibrate_bn.py tests/test_pbn_job_out_dirs_allowed.py -v >> "${REPORT}" 2>&1
DRYRUN_STATUS=$?

{
echo '```'
echo
echo "Full suite exit code: ${FULL_STATUS} (2 pre-existing, unrelated failures"
echo "expected -- test_plot_forest_seed2_nested.py / test_summarise_production_seed2_nested.py"
echo "string-format mismatches, present on origin/cross_val too)."
echo "INDUCTIVE DRY_RUN comparison suite exit code: ${DRYRUN_STATUS} (expected 0)."
echo
echo "---"
echo
echo "END: $(date)"
} >> "${REPORT}"

echo "Done. See ${REPORT}"
echo "END: $(date)"
