#!/bin/bash
#SBATCH --job-name=select_v1_nested_seed2
#SBATCH --account=sk036
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Re-derives model selection for scripts/hyperparameter_sweep/
# score_nested_seed2.py's nested-CV BYOL sweep, restricted to the 16
# VICReg-ON ("v1") configs -- VICReg is fixed ON as a design choice (sw>0
# final backbones showed VICReg-off collapses under supervision; see
# claude/handover-nested-cv.md item 6). Pure CSV/JSON arithmetic over the
# already-computed lr_encoder_f1_table.csv -- no embeddings are re-read, no
# classifiers are re-fit. Writes selection_v1_fold<i>.json next to (and
# without touching) score_nested_seed2.py's own selection_fold<i>.json.
#
# DRY_RUN=1: print the select_v1_nested_seed2.py command without running it.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- `python
#   scripts/hyperparameter_sweep/select_v1_nested_seed2.py ${EXTRA_ARGS:-}`,
#   default --scoring-dir outputs/grid_byol/selection, every fold present
#   in that dir's lr_encoder_f1_table.csv.
# INDUCTIVE=1: --scoring-dir outputs/inductive/grid_byol/selection
#   (score_nested_seed2.py's own --out-dir above, same INDUCTIVE=1 run),
#   --folds $FOLDS.

echo "START: $(date)"
# SUPLAT_REPO_ROOT overridable via env (outputs/logs/inductive/
# 05_incident_grid_byol_deletion.md) so a DRY_RUN test can point this script
# at a scratch tree instead of the real repo root. Default unchanged.
SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"
cd "${SUPLAT_REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

DRY_RUN="${DRY_RUN:-0}"
INDUCTIVE="${INDUCTIVE:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
read -ra FOLDS_ARR <<< "${FOLDS}"

if [ "${INDUCTIVE}" = "1" ]; then
    CMD=(python scripts/hyperparameter_sweep/select_v1_nested_seed2.py
        --scoring-dir outputs/inductive/grid_byol/selection
        --folds "${FOLDS_ARR[@]}"
    )
else
    CMD=(python scripts/hyperparameter_sweep/select_v1_nested_seed2.py)
fi

echo "[CMD] ${CMD[*]} ${EXTRA_ARGS:-}"
if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}" ${EXTRA_ARGS:-}
fi

echo "END: $(date)"
