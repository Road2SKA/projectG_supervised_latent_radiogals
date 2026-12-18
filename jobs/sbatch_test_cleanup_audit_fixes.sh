#!/bin/bash
#SBATCH --job-name=test_cleanup_audit_fixes
#SBATCH --account=sk036
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/cleanup/tests/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/cleanup/tests/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only. Run `mkdir -p outputs/logs/cleanup/tests` before submitting
# this job -- sbatch does not create missing --output/--error directories.
#
# Runs:
#   1. The two NEW tests from the outputs/logs/cleanup/00_audit.md
#      low-risk-items pass:
#        - tests/test_noise_robustness_nested_pbn_suplat_env.py --
#          jobs/sbatch_noise_robustness_nested_pbn.sh / _merge.sh's
#          PERSIST_DIR -> SUPLAT_PERSIST_DIR migration: static text checks
#          (no unprefixed hardcode left) + DRY_RUN subprocess checks that
#          the override actually takes effect and the no-override default
#          is byte-identical to before.
#        - tests/test_check_notebook_rename_repo_path.py --
#          scripts/check_notebook_rename.py's REPO constant now derived
#          from Path(__file__) instead of a hardcoded absolute path.
#   2. The existing regression suite for the one script these job-script
#      edits call into but did not themselves modify:
#      tests/test_noise_robustness_nested.py (scripts/noise_robustness_
#      nested.py's own orchestration logic) -- a safety net that the
#      PERSIST_DIR plumbing change didn't break anything downstream.
#
# Nothing here touches the real repo's outputs/ tree -- every test builds
# its own tmp_path sandbox (the two DRY_RUN subprocess tests call the job
# scripts with DRY_RUN=1, which never runs python or writes to disk);
# tests/conftest.py's session-scoped guard fails the whole run if
# anything under outputs/ is created/deleted/modified anyway.
#
# Usage:
#   mkdir -p outputs/logs/cleanup/tests
#   sbatch jobs/sbatch_test_cleanup_audit_fixes.sh

set -uo pipefail   # NOT -e: want the full pytest report even if one file fails

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/cleanup/tests

echo "=== 1. New cleanup-fix tests ==="
python -m pytest \
    tests/test_noise_robustness_nested_pbn_suplat_env.py \
    tests/test_check_notebook_rename_repo_path.py \
    -v
NEW_EXIT=$?

echo
echo "=== 2. Existing regression suite for the script these jobs call into ==="
python -m pytest \
    tests/test_noise_robustness_nested.py \
    -v
REGRESSION_EXIT=$?

echo
echo "Done. (new tests exit=${NEW_EXIT}, regression suite exit=${REGRESSION_EXIT})"
echo "END: $(date)"
[ "${NEW_EXIT}" = "0" ] && [ "${REGRESSION_EXIT}" = "0" ]
