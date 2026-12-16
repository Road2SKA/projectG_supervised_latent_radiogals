#!/bin/bash
#SBATCH --job-name=summarise_seed_noise
#SBATCH --account=sk036
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/seed_noise/04_summarise/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/seed_noise/04_summarise/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# NOTE (CLAUDE.md "SLURM log placement"): run
# `mkdir -p outputs/logs/seed_noise/04_summarise` before submitting this
# job -- sbatch does not create missing --output/--error directories (this
# is also done automatically by jobs/seed_noise/submit_seed_noise_fold0.sh
# before it submits this job as part of the chain).
#
# Runs tests/test_summarise_seed_noise.py first (tiny fake test_metrics.json/
# test_probs.npy trees under tmp_path -- never touches the real outputs/
# tree); only if that passes does it run scripts/summarise_seed_noise.py for
# real, which reads outputs/final_classifiers/, outputs/inductive/
# final_classifiers/, and outputs/seed_noise/{transductive,inductive}/
# final_classifiers/ -- read-only, CPU-only -- and writes the single report
# outputs/logs/seed_noise/seed_noise.md.
#
# SEEDS (default "2 3 4"): forwarded straight to --seeds (space-separated,
# becomes nargs="+" ints) -- training_seed_2 is always the baseline
# replicate (--baseline-seed 2, read from outputs/final_classifiers/
# directly, no training_seed_<N> subdirectory).
#
# Usage:
#   mkdir -p outputs/logs/seed_noise/04_summarise
#   sbatch jobs/seed_noise/sbatch_summarise_seed_noise.sh
#   SEEDS="2 3" sbatch jobs/seed_noise/sbatch_summarise_seed_noise.sh

set -uo pipefail   # NOT -e: must still report a test failure cleanly before skipping the real run

echo "START: $(date)"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/seed_noise/04_summarise

SEEDS="${SEEDS:-2 3 4}"

echo "=== 1. tests/test_summarise_seed_noise.py ==="
python -m pytest tests/test_summarise_seed_noise.py -v
TEST_EXIT=$?

if [ "${TEST_EXIT}" != "0" ]; then
    echo "Tests FAILED (exit ${TEST_EXIT}) -- not running the real summary." >&2
    echo "END: $(date)"
    exit 1
fi

echo
echo "=== 2. scripts/summarise_seed_noise.py (real data, SEEDS=${SEEDS}) ==="
# shellcheck disable=SC2086
python scripts/summarise_seed_noise.py \
    --repo-root . \
    --seeds ${SEEDS} \
    --baseline-seed 2 \
    --out outputs/logs/seed_noise/seed_noise.md
SUMMARISE_EXIT=$?

echo "Done. (test exit=${TEST_EXIT}, summarise exit=${SUMMARISE_EXIT})"
echo "END: $(date)"
[ "${SUMMARISE_EXIT}" = "0" ]
