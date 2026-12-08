#!/bin/bash
#SBATCH --job-name=extract_nested_seed2
#SBATCH --account=sk036
#SBATCH --array=0-31
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%A_%a.err
#SBATCH --partition=normal
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Prerequisite for sbatch_score_nested_seed2.sh on the full 32-config grid:
# training (sbatch_hpsweep_nested_seed2.sh) only produces byol_model_best.pt
# per fold, not the labelled_train_{encodings,projections}.npy / train_index.npy
# score_nested_seed2.py actually reads -- those come from
# scripts/extract_cv_projections.py (see jobs/sbatch_extract_cv_projections.sh
# for the existing seed-2/production precedent this mirrors). At f_label=1.0
# the unlabelled pool is empty for every fold (checked: unlabelled_train_idx_f1.npy
# has 0 rows in all 5 folds), so this is bounded to ~6000 labelled + ~1500 test
# images per fold -- quick, unlike full-dataset extraction runs elsewhere.
#
# Same 32-config grid/index arithmetic as sbatch_hpsweep_nested_seed2.sh.
# pd128_qext_v1_wd1e-3_lrconst (index 6) is skipped -- it's the reused
# production backbone and already has its extraction done.

echo "START: $(date)  TASK_ID=${SLURM_ARRAY_TASK_ID}"
REPO_ROOT=/users/mbredber/p3_SUPLAT
cd "${REPO_ROOT}"
source /users/mbredber/p3_SUPLAT/.venv/bin/activate

PD_TAGS=("pd128" "pd512")
AUG_VALUES=("quart_ext" "quart")
AUG_TAGS=("qext" "qsmp")
VIC_TAGS=("v0" "v1")
WD_TAGS=("wd1e-4" "wd1e-3")
LR_TAGS=("lrconst" "lrstep")

i=${SLURM_ARRAY_TASK_ID}
pd_i=$(( i / 16 ))
aug_i=$(( (i % 16) / 8 ))
vic_i=$(( (i % 8) / 4 ))
wd_i=$(( (i % 4) / 2 ))
lr_i=$(( i % 2 ))

RUN_NAME="${PD_TAGS[$pd_i]}_${AUG_TAGS[$aug_i]}_${VIC_TAGS[$vic_i]}_${WD_TAGS[$wd_i]}_${LR_TAGS[$lr_i]}"
echo "Run: ${RUN_NAME}"

if [ "${RUN_NAME}" = "pd128_qext_v1_wd1e-3_lrconst" ]; then
    echo "[SKIP] ${RUN_NAME}: reused production backbone, already extracted"
    exit 0
fi

RUNS_ROOT="outputs/hyperparameter_tuning_nested_seed2/byol_runs"
RUN_DIR=$(ls -dt "${RUNS_ROOT}/${RUN_NAME}_"* 2>/dev/null | head -1)
if [ -z "${RUN_DIR}" ]; then
    echo "ERROR: could not find run dir matching ${RUNS_ROOT}/${RUN_NAME}_*"
    exit 1
fi
echo "Run dir: ${RUN_DIR}"

python scripts/extract_cv_projections.py \
    --run-dir      "${RUN_DIR}" \
    --data-dir     data/preprocessed/lotss \
    --splits-dir   outputs/data_splits/2 \
    --f-label      1.0 \
    --augmentation "${AUG_VALUES[$aug_i]}" \
    --batch-size   512 \
    --workers      4

echo "END: $(date)"
