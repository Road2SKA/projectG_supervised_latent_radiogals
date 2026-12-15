#!/bin/bash
#SBATCH --job-name=check_inductive_stage
#SBATCH --account=sk036
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --partition=normal
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/inductive/checks/%x-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only wrapper for scripts/check_inductive_stage.py -- verifies one
# stage of the inductive fold-0 chain (outputs/logs/inductive/02_run_order.md)
# against its own "Check" bullet: reads already-written logs/JSON/.pt
# files, trains/fits/scores nothing. Writes
# outputs/logs/inductive/checks_stage<N>.md and exits non-zero if any
# individual check failed.
#
# STAGE env var (required, 1-11) selects which stage to check; FOLD
# (default 0) which fold.
#
# Run `mkdir -p outputs/logs/inductive/checks` before submitting this job
# -- sbatch does not create missing --output/--error directories.
#
# Usage:
#   mkdir -p outputs/logs/inductive/checks
#   STAGE=1 sbatch jobs/inductive_checks/sbatch_check_inductive_stage.sh
#   STAGE=5 FOLD=0 sbatch jobs/inductive_checks/sbatch_check_inductive_stage.sh

set -uo pipefail

: "${STAGE:?Set STAGE=<1-11>}"
FOLD="${FOLD:-0}"

echo "START: $(date)  STAGE=${STAGE} FOLD=${FOLD}"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate
mkdir -p outputs/logs/inductive/checks

python scripts/check_inductive_stage.py --stage "${STAGE}" --fold "${FOLD}"
STATUS=$?

echo "END: $(date)  exit=${STATUS}"
exit "${STATUS}"
