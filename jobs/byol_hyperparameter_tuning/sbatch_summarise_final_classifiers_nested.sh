#!/bin/bash
#SBATCH --job-name=summarise_final_classifiers_nested
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises outputs/final_classifiers/ (the nested-CV production
# layout -- jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh +
# jobs/sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh + Supervised) into
# long.csv/means.csv/paired.csv/input_comparison.csv under
# outputs/final_classifiers/summary/, via
# scripts/summarise_production_seed2.py --prod-dir final_classifiers
# --layout nested. This exact invocation previously only existed as a
# hand-run command printed at the end of jobs/_archive/submit_pbn_chain.sh
# ("run by hand on the login node once prod_heads/prod_knnrf finish") --
# never its own submittable job; wrapping it here is what lets this job
# carry the INDUCTIVE/FOLDS switches the rest of this chain uses. No
# --gres=gpu -- just reads JSON and writes CSV.
#
# DRY_RUN=1: print the summarise_production_seed2.py command without
# running it.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from the hand-run command above --
#   --prod-dir final_classifiers --layout nested.
# INDUCTIVE=1: --prod-dir inductive/final_classifiers --layout nested,
#   writing outputs/inductive/final_classifiers/summary/long.csv in the
#   SAME format (write_long_csv() is --layout-agnostic about its output
#   schema; --layout only selects which check_completion()/load_rows_*
#   path reads the input tree). FOLDS has no effect -- this script has no
#   --folds concept at all; it summarises whatever test_metrics.json rows
#   already exist under --prod-dir, however many folds that is.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"   # accepted for interface consistency; unused (see header)

if [ "${INDUCTIVE}" = "1" ]; then
    PROD_DIR_ARG="inductive/final_classifiers"
else
    PROD_DIR_ARG="final_classifiers"
fi

echo "=== summarise_final_classifiers_nested — $(date) ==="

CMD=(python scripts/summarise_production_seed2.py --prod-dir "${PROD_DIR_ARG}" --layout nested)
echo "[CMD] ${CMD[*]}"
if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}"
fi

echo "=== Done — $(date) ==="
