"""
Diagnose the quart_ext augmentation pipeline against a trained BYOL checkpoint.

Two checks, both on the first N (default 500) sources of train_index.npy
for a given run (same index convention as extract_cv_projections.py: these
are dataset-level indices into images_filtered.npy, saved by that script at
<run_dir>/data/byol/train_index.npy):

  1. Pixel statistics of x1 (clean) vs x1_trans (quart_ext-augmented) as
     returned by suplat.data.data_samplers.UnlabelledBYOLDataset — dtype,
     shape, min, max, mean, std, and the std of a 10x10 corner patch (a
     proxy for background noise level, since these are radio-source cutouts
     with a near-empty background and a bright source nearer the centre).

  2. Mean cosine similarity, encoder(transformed) vs encoder(clean), for
     EACH quart_ext component applied in isolation, for the full quart_ext
     pipeline, and for clean-vs-clean (sanity check: must be exactly 1.0,
     since the encoder is in eval() mode and no_grad — a deterministic
     forward pass of the same input twice cannot differ).

Everything here reuses UnlabelledBYOLDataset and the exact same transform
objects/parameters as get_augmentation("quart_ext") (suplat/data/augmentations.py),
so "transform X alone" is directly comparable to "all of them composed".

Usage:
  python scripts/diagnose_quart_ext.py \
      --run-dir $PERSIST_DIR/outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_1/training_seed_1 \
      --data-dir data/preprocessed/lotss \
      --n-images 500 \
      --seed 42
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from suplat.data.augmentations import (
    GaussianNoise, IntensityScaling, QuarterTurnRotation, get_augmentation,
)
from suplat.data.data_samplers import UnlabelledBYOLDataset
from suplat.models.byol_models import BYOLEfficientNetB0

# ── args ──────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--run-dir",  required=True, type=Path,
                help="training_seed_N dir containing byol_model_best.pt and data/byol/train_index.npy")
ap.add_argument("--data-dir", default="data/preprocessed/lotss", type=Path,
                help="Dir with images_filtered.npy")
ap.add_argument("--n-images", type=int, default=500,
                help="Number of training sources to diagnose (first N of train_index.npy)")
ap.add_argument("--seed", type=int, default=42,
                help="Fixed seed for every augmented draw below (reproducibility)")
args = ap.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── load images (same /255 scaling as train_byol.py and extract_cv_projections.py —
#    images_filtered.npy is stored on disk in raw ~0-255 scale; dividing here
#    reproduces the [0, 1]-ish range the encoder was actually trained on) ──────
images_path = args.data_dir / "images_filtered.npy"
images = np.load(images_path).astype(np.float32) / 255.0
print(f"Loaded images: {images.shape}, range [{images.min():.4f}, {images.max():.4f}]")

# ── first N sources of train_index.npy (dataset-level indices, as written by
#    extract_cv_projections.py into <run_dir>/data/byol/train_index.npy) ──────
train_index_path = args.run_dir / "data" / "byol" / "train_index.npy"
train_index = np.load(train_index_path)
idx = train_index[: args.n_images]
print(f"Using first {len(idx)} of {len(train_index)} train_index.npy entries")
img_subset = images[idx]  # (N, 89, 89)

# ── load the trained BYOL checkpoint, encoder in eval mode ──────────────────
ckpt_path = args.run_dir / "byol_model_best.pt"
print(f"\nLoading model from {ckpt_path} ...")
ckpt = torch.load(ckpt_path, map_location="cpu")
cfg = ckpt["config"]
model = BYOLEfficientNetB0(
    projection_dim=cfg["projection_dim"],
    hidden_dim=cfg["hidden_dim"],
    bn_momentum=0.1,
    feature_compression_mode=cfg.get("projector", "mlp"),
)
model.load_state_dict(ckpt["model_state_dict"])
model = model.to(device)
model.eval()  # eval mode: BatchNorm uses running stats, Dropout is a no-op —
               # required for both checks (deterministic + matches how
               # extract_cv_projections.py extracts embeddings).
print("  Model loaded OK (eval mode).")


def collect_x1_x1trans(transform, seed):
    """Run UnlabelledBYOLDataset(img_subset, transform=transform) once and
    stack (x1, x1_trans) into two (N, 1, 89, 89) tensors.

    transform=None reproduces UnlabelledBYOLDataset's own fallback
    (img_aug = img.clone(), i.e. x1_trans == x1 bit-for-bit) — used for the
    "clean" reference and the clean-vs-clean sanity check.

    num_workers=0 (single process): the fixed torch.manual_seed(seed) right
    before iterating is then the *only* RNG state the transform's internal
    torch.rand/randn/randint calls (see augmentations.py) see, so this alone
    is enough for reproducibility here — no DataLoader worker reseeding to
    worry about, unlike the multi-worker case in extract_cv_projections.py.
    """
    torch.manual_seed(seed)
    ds = UnlabelledBYOLDataset(img_subset, transform=transform)
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)
    x1, x1_trans, _, _ = next(iter(loader))
    return x1, x1_trans


@torch.no_grad()
def encode(x):
    """1280-d encoder output, eval mode, no_grad — same call as
    extract_raw_embeddings_from_loader in suplat/trainer/trainer.py."""
    return model.online_encoder(x.to(device)).cpu().numpy()


def row_cosine_mean(a, b):
    """Mean cosine similarity between matching rows of two (N, D) arrays."""
    a_n = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_n = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float(np.mean(np.sum(a_n * b_n, axis=1)))


def pixel_stats(x, name):
    """dtype/shape/min/max/mean/std, plus std of a 10x10 corner patch (a
    proxy for background noise level in these radio cutouts)."""
    corner = x[:, :, :10, :10]  # top-left 10x10, all N images — same spatial
                                # slice of the TENSOR regardless of transform;
                                # note that after RandomResizedCrop this no
                                # longer corresponds to the same patch of sky.
    print(f"  {name}:")
    print(f"    dtype={x.dtype}  shape={tuple(x.shape)}")
    print(f"    min={x.min():.4f}  max={x.max():.4f}  "
          f"mean={x.mean():.4f}  std={x.std():.4f}")
    print(f"    corner(10x10) std={corner.std():.4f}")


# =============================================================================
# CHECK 1 — pixel statistics, x1 (clean) vs x1_trans (full quart_ext)
# =============================================================================
print(f"\n{'=' * 70}\nCHECK 1 — pixel statistics (N={len(idx)}, seed={args.seed})\n{'=' * 70}")

quart_ext = get_augmentation("quart_ext")
x1_clean, x1_trans_full = collect_x1_x1trans(quart_ext, args.seed)
pixel_stats(x1_clean, "x1 (clean)")
pixel_stats(x1_trans_full, "x1_trans (full quart_ext)")

# ── precompute the clean encoding once — reference for every row below ──────
clean_enc = encode(x1_clean)

# =============================================================================
# CHECK 2 — mean cosine similarity to the clean encoding, per transform
# =============================================================================
print(f"\n{'=' * 70}\nCHECK 2 — mean cosine similarity vs. clean encoding "
      f"(N={len(idx)}, seed={args.seed})\n{'=' * 70}")

# Each entry uses EXACTLY the same transform object/parameters as the
# corresponding step inside get_augmentation("quart_ext") (augmentations.py),
# applied alone instead of composed, so these are directly comparable to the
# "full pipeline" row below (which is literally their composition).
individual_transforms = {
    "RandomResizedCrop":   T.RandomResizedCrop(89, scale=(0.5, 1.0)),
    "HorizontalFlip":      T.RandomHorizontalFlip(),
    "VerticalFlip":        T.RandomVerticalFlip(),
    "QuarterTurnRotation": QuarterTurnRotation(),
    "GaussianNoise":       GaussianNoise(std=0.05),
    "IntensityScaling":    IntensityScaling(scale=0.2),
}

results = {}

# "clean vs clean": transform=None on a FRESH pass. Sanity check that the
# eval-mode encoder is deterministic — this must come out as 1.0 (up to
# floating-point rounding), or something downstream (BN still in train mode,
# unseeded dropout, etc.) is non-deterministic and the other numbers in this
# script aren't trustworthy either.
_, x1_trans_clean2 = collect_x1_x1trans(None, args.seed)
results["clean vs clean"] = row_cosine_mean(encode(x1_trans_clean2), clean_enc)

for name, transform in individual_transforms.items():
    _, x1_trans = collect_x1_x1trans(transform, args.seed)
    results[name] = row_cosine_mean(encode(x1_trans), clean_enc)

results["full quart_ext pipeline"] = row_cosine_mean(encode(x1_trans_full), clean_enc)

print(f"{'transform':<24s} mean cosine sim vs. clean")
for name, sim in results.items():
    print(f"  {name:<22s} {sim:.4f}")

print("\nDone.")
