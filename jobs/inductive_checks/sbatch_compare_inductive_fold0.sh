#!/bin/bash
#SBATCH --job-name=compare_inductive_fold0
#SBATCH --account=sk036
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --partition=normal
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Runs tests/test_compare_inductive_fold0.py first (tiny fake CSVs/JSON
# under tmp_path -- never touches the real outputs/ trees); only if that
# passes does it run scripts/compare_inductive_fold0.py for real, which
# reads outputs/final_classifiers/summary/{long,means}.csv,
# outputs/inductive/final_classifiers/summary/long.csv, and the
# grid_byol/grid_classifiers selection_*.json/config.json files under both
# outputs/ and outputs/inductive/ -- read-only, CPU-only (pure CSV/JSON
# parsing, no embeddings/checkpoints touched) -- and writes the single
# comparison report outputs/logs/inductive/06_comparison.md.
#
# Run `mkdir -p outputs/logs/inductive/checks` before submitting this job
# -- sbatch does not create missing --output/--error directories.
#
# Usage:
#   mkdir -p outputs/logs/inductive/checks
#   sbatch jobs/inductive_checks/sbatch_compare_inductive_fold0.sh

set -uo pipefail   # NOT -e: must still report a test failure cleanly before skipping the real run

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

echo "=== 1. tests/test_compare_inductive_fold0.py ==="
python -m pytest tests/test_compare_inductive_fold0.py -v
TEST_EXIT=$?

if [ "${TEST_EXIT}" != "0" ]; then
    echo "Tests FAILED (exit ${TEST_EXIT}) -- not running the real comparison." >&2
    echo "END: $(date)"
    exit 1
fi

echo
echo "=== 2. scripts/compare_inductive_fold0.py (real data) ==="
python scripts/compare_inductive_fold0.py \
    --transductive-root outputs \
    --inductive-root outputs/inductive \
    --out outputs/logs/inductive/06_comparison.md
COMPARE_EXIT=$?

echo "Done. (test exit=${TEST_EXIT}, compare exit=${COMPARE_EXIT})"
echo "END: $(date)"
[ "${COMPARE_EXIT}" = "0" ]
