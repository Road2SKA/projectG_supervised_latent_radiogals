#!/bin/bash
#SBATCH --job-name=score_nested_seed2
#SBATCH --account=sk036
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only (scikit-learn, no torch/GPU): scores the nested-CV BYOL sweep
# via scripts/hyperparameter_sweep/score_nested_seed2.py. Moved here from
# the login node after a direct run there got SIGKILLed (exit 137) partway
# through fold 2 — the login node polices sustained multi-core CPU use
# (RandomForestClassifier n_jobs=-1 over 48 cores), it's not a memory issue
# (login node had ~500G free). --cpus-per-task=4 keeps n_jobs=-1 bounded to
# what SLURM actually allocates.
#
# Default (no args): all 32 configs, but only the reused production
# backbone ("pd128_qext_v1_wd1e-3_lrconst") has a complete data/byol/
# extraction right now -- every other config is skipped with a [SKIP] line
# until the rest of the sweep finishes training. Pass extra CLI args
# through EXTRA_ARGS, e.g.:
#   EXTRA_ARGS="--configs pd128_qext_v1_wd1e-3_lrconst" sbatch jobs/byol_hyperparameter_tuning/sbatch_score_nested_seed2.sh
#
# DRY_RUN=1: print the score_nested_seed2.py command without running it.
#
# ── INDUCTIVE / FOLDS switches (outputs/logs/inductive/00_audit.md) ────────
# INDUCTIVE=0 (default): unchanged from origin/cross_val -- `python
#   scripts/hyperparameter_sweep/score_nested_seed2.py ${EXTRA_ARGS:-}`,
#   every default (--sweep-root outputs/grid_byol, --folds 0..4, reuse ON).
# INDUCTIVE=1: --no-reuse (the production backbone substitution is invalid
#   for an inductive sweep -- see score_nested_seed2.py's own --no-reuse
#   help), --folds $FOLDS, --sweep-root outputs/inductive/grid_byol,
#   --out-dir outputs/inductive/grid_byol/selection, --expect-configs 16
#   (all 16 v1 configs must resolve and score for every requested fold --
#   exits non-zero otherwise instead of silently writing a header-only
#   CSV, see outputs/logs/inductive/04_stage3_bugfix.md). EXTRA_ARGS still
#   appended after, so e.g. --configs can still be passed through.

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
    CMD=(python scripts/hyperparameter_sweep/score_nested_seed2.py
        --no-reuse
        --folds "${FOLDS_ARR[@]}"
        --sweep-root outputs/inductive/grid_byol
        --out-dir outputs/inductive/grid_byol/selection
        --expect-configs 16
    )
else
    CMD=(python scripts/hyperparameter_sweep/score_nested_seed2.py)
fi

echo "[CMD] ${CMD[*]} ${EXTRA_ARGS:-}"
if [ "${DRY_RUN}" != "1" ]; then
    "${CMD[@]}" ${EXTRA_ARGS:-}
fi

echo "END: $(date)"
