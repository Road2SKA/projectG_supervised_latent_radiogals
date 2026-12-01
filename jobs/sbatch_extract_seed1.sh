#!/bin/bash
#SBATCH --job-name=extract_seed1
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# Extracts 128-d projections and 1280-d encodings (+ dataset-level index
# arrays) for the seed-1/sw=0/f=1.0 non-CV BYOL run trained by
# sbatch_byol_seed1_sw0.sh, using extract_cv_projections.py --no-cv.
#
# Uses --augmentation quart_ext_nonoise (quart_ext minus GaussianNoise — see
# suplat/data/augmentations.py) for the K augmented training views, to isolate
# how much of the quart_ext-vs-clean cosine-similarity gap seen earlier comes
# from the noise term specifically. --force is intentionally NOT passed: the
# existing clean projections/encodings and the quart_ext augmented views
# (labelled_train_*_aug-quart_ext.npy) are untouched; only the new
# quart_ext_nonoise views (a different filename — see extract_cv_projections.py)
# get computed, since the augmentation name is now folded into the aug
# filenames and that specific file doesn't exist yet.

PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

RUN_DIR="${PERSIST_DIR}/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_1/training_seed_1"
SPLITS_DIR="${PERSIST_DIR}/data_splits/1"
BYOL_DIR="${RUN_DIR}/data/byol"

echo "=== extract_seed1 — $(date) ==="
echo "RUN_DIR:    ${RUN_DIR}"
echo "SPLITS_DIR: ${SPLITS_DIR}"

python scripts/extract_cv_projections.py \
    --run-dir "${RUN_DIR}" \
    --data-dir data/preprocessed/lotss \
    --splits-dir "${SPLITS_DIR}" \
    --f-label 1.0 \
    --augmentation quart_ext_nonoise \
    --no-cv \
    --k-views 10 \
    --aug-seed-base 1000

echo ""
echo "=== data/byol/ contents ==="
python - "${BYOL_DIR}" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np

byol_dir = Path(sys.argv[1])
for p in sorted(byol_dir.glob("*.npy")):
    try:
        arr = np.load(p, mmap_mode="r")
        print(f"{p.name}: {arr.shape}")
    except ValueError:
        # Pickled object (e.g. a dict saved via np.save), not a plain ndarray.
        arr = np.load(p, allow_pickle=True)
        print(f"{p.name}: {type(arr.item()) if arr.ndim == 0 else arr.shape} (object array)")
PYEOF

echo ""
echo "=== augmented-view sanity check (labelled_train_encodings, aug=quart_ext_nonoise) ==="
python - "${BYOL_DIR}" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np

byol_dir = Path(sys.argv[1])
clean = np.load(byol_dir / "labelled_train_encodings.npy")  # (N, 1280)
# Filename now carries the augmentation name (see extract_cv_projections.py),
# so this points at the quart_ext_nonoise views specifically, not quart_ext.
aug = np.load(byol_dir / "labelled_train_encodings_aug-quart_ext_nonoise.npy")  # (K, N, 1280)
K = aug.shape[0]


def row_cosine_mean(a, b):
    """Mean cosine similarity between matching rows of two (N, D) arrays."""
    a_n = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_n = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float(np.mean(np.sum(a_n * b_n, axis=1)))


print("Mean cosine similarity, view k vs. clean encodings:")
for k in range(K):
    sim = row_cosine_mean(aug[k], clean)
    print(f"  view {k}: {sim:.4f}")

print(f"\nMean cosine similarity, view 0 vs. view 1: "
      f"{row_cosine_mean(aug[0], aug[1]):.4f}")

any_identical = any(
    np.array_equal(aug[i], aug[j])
    for i in range(K) for j in range(i + 1, K)
)
print(f"\nAny two views exactly identical (np.array_equal): {any_identical}")
PYEOF

echo "=== Done — $(date) ==="
