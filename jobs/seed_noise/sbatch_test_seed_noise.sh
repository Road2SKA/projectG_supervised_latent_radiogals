#!/bin/bash
#SBATCH --job-name=test_seed_noise
#SBATCH --account=sk036
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/seed_noise/00_tests/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/seed_noise/00_tests/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only. Run `mkdir -p outputs/logs/seed_noise/00_tests` before
# submitting this job -- sbatch does not create missing --output/--error
# directories.
#
# Runs:
#   1. The NEW seed-noise tests (tests/test_seed_noise_jobs_dry_run.py,
#      tests/test_summarise_seed_noise.py) -- the SEEDS/SEED_NOISE_ROOT
#      additions to the 5 reused job scripts (byte-identical-when-unset +
#      new-behavior checks) and scripts/summarise_seed_noise.py.
#   2. The existing inductive-mode + directly-touched-file regression
#      suites, to catch any regression these edits could have introduced
#      in code this session did NOT intend to change:
#        - tests/test_inductive_jobs_dry_run.py, test_inductive_mode.py,
#          test_compare_inductive_fold0.py, test_submit_inductive_fold0_chain.py
#          (the inductive-mode fold-0 chain these 5 job scripts also serve)
#        - tests/test_pbn_job_out_dirs_allowed.py (ALLOWED_OUTPUT_SUBDIRS --
#          this session added "seed_noise" to train_head.py/train_knn_rf.py/
#          train_supervised.py's copies of this list)
#        - tests/test_recalibrate_bn.py (scripts/recalibrate_bn.py itself,
#          unchanged, but exercised by the recalibrate job script this
#          session edited)
#        - tests/test_train_final_backbones_nested_seed2_v1_dry_run.py (the
#          un-fixed sibling of the labelfix script this session edited --
#          same SELECTED-parsing/output-tree machinery, never touched, but
#          worth a regression check given how similar the two scripts are)
#
# Nothing here touches the real repo's outputs/ tree (every test builds its
# own tmp_path sandbox) -- tests/conftest.py's session-scoped guard fails
# the whole run if anything under outputs/ is created/deleted/modified
# anyway.
#
# Usage:
#   mkdir -p outputs/logs/seed_noise/00_tests
#   sbatch jobs/seed_noise/sbatch_test_seed_noise.sh

set -uo pipefail   # NOT -e: want the full pytest report even if one file fails

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/seed_noise/00_tests

echo "=== 1. New seed-noise tests ==="
python -m pytest \
    tests/test_seed_noise_jobs_dry_run.py \
    tests/test_summarise_seed_noise.py \
    -v
NEW_EXIT=$?

echo
echo "=== 2. Existing inductive-mode + directly-touched-file regression suites ==="
python -m pytest \
    tests/test_inductive_jobs_dry_run.py \
    tests/test_inductive_mode.py \
    tests/test_compare_inductive_fold0.py \
    tests/test_submit_inductive_fold0_chain.py \
    tests/test_pbn_job_out_dirs_allowed.py \
    tests/test_recalibrate_bn.py \
    tests/test_train_final_backbones_nested_seed2_v1_dry_run.py \
    -v
REGRESSION_EXIT=$?

echo
echo "Done. (new tests exit=${NEW_EXIT}, regression suites exit=${REGRESSION_EXIT})"
echo "END: $(date)"
[ "${NEW_EXIT}" = "0" ] && [ "${REGRESSION_EXIT}" = "0" ]
