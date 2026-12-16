#!/bin/bash
#SBATCH --job-name=test_suplat_env_rename
#SBATCH --account=sk036
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Tests the SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR rename (jobs 5648469/5648470:
# the cluster's own $PROJECT leaked into the old ${PROJECT:-default}
# fallback pattern via --export=ALL, sending `cd` to
# /capstor/store/cscs/ska/sk036 instead of the repo) AND
# submit_inductive_fold0_chain.sh's own new DRY_RUN gate (2026-12-16: that
# script was run directly with DRY_RUN=1, which the script itself ignored
# at the time -- it called `sbatch` unconditionally; only a coincidence of
# --export=ALL forwarding DRY_RUN=1 into each submitted job's own per-job
# flag kept anything from actually training). CPU-only, no GPU -- every
# check here is a DRY_RUN bash subprocess, a PATH-stubbed-sbatch bash
# subprocess (never the real scheduler), or a pure-python AST/unit test,
# same convention as sbatch_test_stage3_bugfix.sh. conftest.py's
# session-scoped outputs/ guard (tests/conftest.py) stays on throughout.
#
# Three pre-existing, UNRELATED failures are deselected below (confirmed
# 2026-12-16: `origin/cross_val` and local HEAD are the identical commit,
# so these tests' `git show origin/cross_val:...` comparisons are
# structurally broken regardless of any change in this job -- they would
# fail on a clean checkout of HEAD with zero local changes):
#   test_inductive_jobs_dry_run.py::test_grid_job_inductive_off_matches_origin
#   test_inductive_jobs_dry_run.py::test_score_job_inductive_off_matches_origin
#   test_inductive_jobs_dry_run.py::test_select_v1_job_inductive_off_matches_origin
#   test_score_nested_seed2_resolve_run_dir_no_reuse.py::test_origin_has_no_no_reuse_param
#
# Writes outputs/logs/inductive/05_suplat_env_rename.md. Exits non-zero if
# any of the three pytest invocations below failed.
#
# Run `mkdir -p outputs/logs/inductive/checks` before submitting this job
# -- sbatch does not create missing --output/--error directories.
#
# Usage:
#   mkdir -p outputs/logs/inductive/checks
#   sbatch jobs/inductive_checks/sbatch_test_suplat_env_rename.sh

set -uo pipefail   # NOT -e: every pytest invocation below must run and report, even if one fails

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/inductive/checks

REPORT=outputs/logs/inductive/05_suplat_env_rename.md

{
echo "# SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR rename — test results"
echo
echo "Run on compute node, job ${SLURM_JOB_ID:-<local>}, $(date)."
echo "See the commit message for the bug/fix description -- this file is test OUTPUT only."
echo
echo "---"
echo
} > "${REPORT}"

{
echo "## 1. tests/test_inductive_jobs_dry_run.py -- INDUCTIVE=0 vs origin/cross_val,"
echo "## INDUCTIVE=1 invariants, and the new legacy-env-name immunity regression test"
echo "## (3 pre-existing, unrelated origin-ref failures deselected -- see header comment)"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_inductive_jobs_dry_run.py -v \
    --deselect tests/test_inductive_jobs_dry_run.py::test_grid_job_inductive_off_matches_origin \
    --deselect tests/test_inductive_jobs_dry_run.py::test_score_job_inductive_off_matches_origin \
    --deselect tests/test_inductive_jobs_dry_run.py::test_select_v1_job_inductive_off_matches_origin \
    >> "${REPORT}" 2>&1
T1=$?
echo '```' >> "${REPORT}"
echo >> "${REPORT}"

{
echo "## 2. regression: related existing suites untouched by this rename"
echo "## (1 pre-existing, unrelated origin-ref failure deselected -- see header comment)"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_inductive_mode.py \
    tests/test_score_nested_seed2_no_test_idx.py \
    tests/test_score_nested_seed2_tie_rule.py \
    tests/test_score_nested_seed2_resolve_run_dir_no_reuse.py \
    tests/test_select_v1_nested_seed2.py \
    tests/test_pbn_job_out_dirs_allowed.py \
    tests/test_recalibrate_bn.py -q \
    --deselect tests/test_score_nested_seed2_resolve_run_dir_no_reuse.py::test_origin_has_no_no_reuse_param \
    >> "${REPORT}" 2>&1
T2=$?
echo '```' >> "${REPORT}"
echo >> "${REPORT}"

{
echo "## 3. tests/test_submit_inductive_fold0_chain.py -- the chain script's new"
echo "## DRY_RUN gate, --skip-stages dependency wiring, and the PATH-stubbed-sbatch"
echo "## safety net (this test file can NEVER reach the real scheduler)"
echo
echo '```'
} >> "${REPORT}"
python -m pytest tests/test_submit_inductive_fold0_chain.py -v >> "${REPORT}" 2>&1
T3=$?
echo '```' >> "${REPORT}"

TOTAL_EXIT=$(( (T1 != 0) + (T2 != 0) + (T3 != 0) ))

{
echo
echo "---"
echo
echo "Exit codes: inductive_jobs_dry_run suite=${T1}  regression suite=${T2}  chain suite=${T3}"
echo "Overall: $([ "${TOTAL_EXIT}" = "0" ] && echo PASS || echo FAIL)"
echo
echo "END: $(date)"
} >> "${REPORT}"

echo "Done. See ${REPORT}  (exit codes: ${T1} ${T2} ${T3})"
echo "END: $(date)"
[ "${TOTAL_EXIT}" = "0" ]
