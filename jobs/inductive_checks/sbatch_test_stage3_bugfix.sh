#!/bin/bash
#SBATCH --job-name=test_stage3_bugfix
#SBATCH --account=sk036
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Tests for the stage-3 resolve_run_dir --no-timestamp bug fix
# (outputs/logs/inductive/04_stage3_bugfix.md). CPU-only, no GPU --
# scikit-learn LogReg/RF/KNN only.
#
# One of these tests (test_integration_score_real_inductive_grid_into_scratch_dir)
# does REAL classifier fits against the REAL trained inductive grid
# (outputs/inductive/grid_byol), but writes to pytest's own tmp_path
# (a scratch dir), never to outputs/inductive/grid_byol/selection/ -- the
# chain's own stage-3 output is untouched by this job.
#
# Writes outputs/logs/inductive/04_stage3_bugfix.md. Exits non-zero if any
# of the three pytest invocations below failed.
#
# Run `mkdir -p outputs/logs/inductive/checks` before submitting this job
# -- sbatch does not create missing --output/--error directories.
#
# Usage:
#   mkdir -p outputs/logs/inductive/checks
#   sbatch jobs/inductive_checks/sbatch_test_stage3_bugfix.sh

set -uo pipefail   # NOT -e: every pytest invocation below must run and report, even if one fails

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/inductive/checks

REPORT=outputs/logs/inductive/04_stage3_bugfix.md

{
echo "# Stage 3 bug fix — test results"
echo
echo "Run on compute node, job ${SLURM_JOB_ID:-<local>}, $(date)."
echo "See outputs/logs/inductive/04_stage3_bugfix.md's own prose (if present) or"
echo "the commit message for the bug/fix description -- this file is test OUTPUT only."
echo
echo "---"
echo
} > "${REPORT}"

{
echo "## 1. resolve_run_dir / fold_is_ready unit tests + --expect-configs tests"
echo "## + the real-tree, scratch-out-dir integration test"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_score_nested_seed2_resolve_run_dir_no_reuse.py -v >> "${REPORT}" 2>&1
T1=$?
echo '```' >> "${REPORT}"
echo >> "${REPORT}"

{
echo "## 2. select_v1_nested_seed2.py fail-loudly tests"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_select_v1_nested_seed2.py -v >> "${REPORT}" 2>&1
T2=$?
echo '```' >> "${REPORT}"
echo >> "${REPORT}"

{
echo "## 3. Regression: related existing tests (unchanged transductive paths,"
echo "## AST no-test-access guards, ALLOWED_OUTPUT_SUBDIRS, inductive job"
echo "## DRY_RUN comparisons, train_byol.py/recalibrate_bn.py inductive tests)"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_score_nested_seed2_no_test_idx.py \
    tests/test_score_nested_seed2_tie_rule.py \
    tests/test_pbn_job_out_dirs_allowed.py \
    tests/test_inductive_jobs_dry_run.py \
    tests/test_inductive_mode.py \
    tests/test_recalibrate_bn.py -q >> "${REPORT}" 2>&1
T3=$?
echo '```' >> "${REPORT}"

TOTAL_EXIT=$(( (T1 != 0) + (T2 != 0) + (T3 != 0) ))

{
echo
echo "---"
echo
echo "Exit codes: resolve_run_dir/expect-configs suite=${T1}  select_v1 suite=${T2}  regression suite=${T3}"
echo "Overall: $([ "${TOTAL_EXIT}" = "0" ] && echo PASS || echo FAIL)"
echo
echo "END: $(date)"
} >> "${REPORT}"

echo "Done. See ${REPORT}  (exit codes: ${T1} ${T2} ${T3})"
echo "END: $(date)"
[ "${TOTAL_EXIT}" = "0" ]
