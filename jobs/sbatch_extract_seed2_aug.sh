#!/bin/bash
#SBATCH --job-name=extract_seed2_aug
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Adds K=10 quart_ext_nonoise augmented-view embeddings (+ dataset-level
# index files) to every seed-2, 5-fold-CV BYOL run used by the old paper
# results, for every (run, fold) pair — see scripts/extract_cv_projections.py.
#
# No --force anywhere: the existing clean labelled_train_{projections,
# encodings}.npy (extracted with --augmentation quart_ext, not
# quart_ext_nonoise, back when these runs were first produced) are left
# completely untouched — --augmentation never affects the clean embeddings
# anyway (extract_embeddings_from_loader always runs on x1, never x1_trans,
# unless use_augmented=True), only train_index.npy/test_index.npy and the
# new labelled_train_{projections,encodings}_aug-quart_ext_nonoise.npy files
# get added.
#
# Run list (21 (w_sup, f_label) combos, verified against both jobs/*.sh
# references and on-disk checkpoints — see the accompanying answer to
# question 1 for the full derivation):
#   - 17 runs have their own per-fold checkpoint: sw0.0_f1; sw0.05_f{0.05,
#     0.1,0.25,0.5,1}; sw0.1_f{0.05,0.1,0.25,0.5,1}; sw0.5_f1; sw1.0_f1;
#     sw10.0_f1; sup-initial_sw{0.05,0.1,0.5}_f1.
#   - 4 runs (sw0.0_f{0.05,0.1,0.25,0.5}) have NO checkpoint of their own —
#     they reuse sw0.0_f1's checkpoint for the SAME fold index (fold k's
#     extraction uses sw0.0_f1/cross_val_k/byol_model_best.pt, not always
#     cross_val_0). sw=0.0 training is label-independent, so for a GIVEN
#     fold, sw0.0_f1's model is equally valid for sw0.0 at any f — the
#     labels never affected training either way — but different folds still
#     see different training-data subsets (5-fold CV splits the images
#     differently per fold), so each fold's backbone has its own, fold-
#     specific random/optimisation variance. Reusing a single fold's
#     checkpoint (e.g. always cross_val_0, as jobs/sbatch_extract_cv_projections.sh
#     :74-75 originally did) would silently mix fold-0's backbone into the
#     "fold 1-4" embeddings for these 4 runs — matching fold-for-fold with
#     sw0.0_f1 keeps every fold internally consistent with its own CV split.
#   - sw0.5_f0.1 / sw1.0_f0.1 exist on disk but are referenced by NO job
#     script in this repo — deliberately excluded.
#
# PERSIST_DIR gotcha (same as sbatch_make_val_split_seed2.sh): seed-2 splits
# AND byol_runs live at $PERSIST_DIR/outputs/... (byol_runs is itself a
# symlink to scratch under there), NOT at $PERSIST_DIR/data_splits/2 like
# seed-1. extract_cv_projections.py doesn't read PERSIST_DIR as an env var —
# it's exported here only because the user asked for the usual guard.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

BYOL_RUNS_BASE="${PERSIST_DIR}/outputs/byol_runs"
SPLITS_DIR="${PERSIST_DIR}/outputs/data_splits/2"
DATA_SEED=2

# ── the 21 runs: suffix (appended to "pd128_qext_v1_wd1e-3_lrconst_"),
#    its --f-label value, and whether it reuses sw0.0_f1's checkpoint ──────
RUN_SUFFIXES=(
    "sw0.0_f1"
    "sw0.05_f0.05" "sw0.05_f0.1" "sw0.05_f0.25" "sw0.05_f0.5" "sw0.05_f1"
    "sw0.1_f0.05"  "sw0.1_f0.1"  "sw0.1_f0.25"  "sw0.1_f0.5"  "sw0.1_f1"
    "sw0.5_f1"
    "sw1.0_f1"
    "sw10.0_f1"
    "sup-initial_sw0.05_f1" "sup-initial_sw0.1_f1" "sup-initial_sw0.5_f1"
    "sw0.0_f0.05" "sw0.0_f0.1" "sw0.0_f0.25" "sw0.0_f0.5"
)
F_LABELS=(
    "1.0"
    "0.05" "0.1" "0.25" "0.5" "1.0"
    "0.05" "0.1" "0.25" "0.5" "1.0"
    "1.0"
    "1.0"
    "1.0"
    "1.0" "1.0" "1.0"
    "0.05" "0.1" "0.25" "0.5"
)
# "yes" marks the 4 runs with no checkpoint of their own (see header comment).
REUSE_SW0_F1=(
    ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""  ""
    "yes" "yes" "yes" "yes"
)

SW0_F1_DIR="${BYOL_RUNS_BASE}/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_${DATA_SEED}/training_seed_${DATA_SEED}"

echo "=== extract_seed2_aug — $(date) ==="
echo "SPLITS_DIR: ${SPLITS_DIR}"
echo "${#RUN_SUFFIXES[@]} runs x 5 folds = $(( ${#RUN_SUFFIXES[@]} * 5 )) (run, fold) targets"

N=0
TOTAL=$(( ${#RUN_SUFFIXES[@]} * 5 ))

for r in "${!RUN_SUFFIXES[@]}"; do
    SUFFIX="${RUN_SUFFIXES[$r]}"
    F_LABEL="${F_LABELS[$r]}"
    RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_${SUFFIX}"
    RUN_DIR="${BYOL_RUNS_BASE}/${RUN_NAME}/data_seed_${DATA_SEED}/training_seed_${DATA_SEED}"

    for FOLD in 0 1 2 3 4; do
        N=$((N + 1))
        AUG_ENC="${RUN_DIR}/cross_val_${FOLD}/data/byol/labelled_train_encodings_aug-quart_ext_nonoise.npy"

        if [ -f "${AUG_ENC}" ]; then
            echo "[${N}/${TOTAL}] [RUN ${SUFFIX} fold ${FOLD}] SKIP (labelled_train_encodings_aug-quart_ext_nonoise.npy already exists)"
            continue
        fi

        # Checkpoint path depends on FOLD for the 4 reuse-runs — same fold
        # index in sw0.0_f1, not a single fold reused everywhere (see header
        # comment on per-fold backbone variance).
        EXTRA_ARGS=()
        if [ "${REUSE_SW0_F1[$r]}" = "yes" ]; then
            EXTRA_ARGS=(--checkpoint "${SW0_F1_DIR}/cross_val_${FOLD}/byol_model_best.pt")
        fi

        echo "[${N}/${TOTAL}] [RUN ${SUFFIX} fold ${FOLD}] running ..."
        python scripts/extract_cv_projections.py \
            --run-dir      "${RUN_DIR}" \
            --data-dir     data/preprocessed/lotss \
            --splits-dir   "${SPLITS_DIR}" \
            --f-label      "${F_LABEL}" \
            --augmentation quart_ext_nonoise \
            --folds        "${FOLD}" \
            --k-views      10 \
            --aug-seed-base 1000 \
            "${EXTRA_ARGS[@]}"

        SHAPE=$(python -c "import numpy as np; print(np.load('${AUG_ENC}', mmap_mode='r').shape)" 2>/dev/null || echo "MISSING")
        echo "[${N}/${TOTAL}] [RUN ${SUFFIX} fold ${FOLD}] done — labelled_train_encodings_aug-quart_ext_nonoise.npy ${SHAPE}"
    done
done

echo "=== Done — $(date) ==="
