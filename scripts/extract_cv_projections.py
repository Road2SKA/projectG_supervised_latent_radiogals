"""
Extract BYOL projections for CV folds using an existing trained model.

For runs where --cross-val was NOT used during training (e.g. sw=0.0_f0.1),
this script re-uses the trained byol_model_best.pt to produce the per-fold
projection files that run_downstream_classifiers.py --cv-fold K expects.

For sw=0.0, labels never affect BYOL training, so the single trained model
is equivalent to per-fold models (which would have converged identically).

Output per fold K:
  <run_dir>/cross_val_K/data/byol/labelled_train_projections.npy
  <run_dir>/cross_val_K/data/byol/test_projections.npy
  <run_dir>/cross_val_K/data/byol/unlabelled_train_projections.npy
  <run_dir>/cross_val_K/data/byol/train_index.npy / test_index.npy / unlabelled_index.npy
      (the dataset-level indices used to build each of the arrays above)
  <run_dir>/cross_val_K/data/byol/labelled_train_projections_aug-<augmentation>.npy  (K, N_train, 128)
  <run_dir>/cross_val_K/data/byol/labelled_train_encodings_aug-<augmentation>.npy   (K, N_train, 1280)
      (only when --k-views > 0 — see below. <augmentation> is --augmentation's
      value, e.g. "quart_ext" or "quart_ext_nonoise", so views drawn from
      different pipelines never collide/overwrite each other.)

Usage:
  python scripts/extract_cv_projections.py \
      --run-dir outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f0.1/data_seed_2/training_seed_2 \
      --data-dir data/preprocessed/lotss \
      --splits-dir outputs/data_splits/2 \
      --f-label 0.1 \
      --augmentation quart_ext \
      [--folds 0 1 2 3 4]  (default: all 5)

  --no-cv: for a run trained without --cross-val, where --splits-dir has no
  cross_val_K/ subdirs (just train_idx.npy/test_idx.npy/labelled_train_idx_f*.npy
  directly). Reads/writes directly under --run-dir / --splits-dir, no fold loop.

  --k-views K [--aug-seed-base S]: additionally extract K reproducible
  augmented views of the labelled TRAINING set only (quart_ext applied,
  encoder/projector in eval mode), seed = S + view index. Independent of the
  clean extraction above: it runs (and is itself skipped/forced independently)
  even when the clean *_projections.npy already exist. Default K=0 means this
  whole block is skipped and nothing about default behaviour changes.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from suplat.data.augmentations import get_augmentation
from suplat.data.data_samplers import UnlabelledBYOLDataset
from suplat.models.byol_models import BYOLEfficientNetB0
from suplat.trainer.trainer import extract_embeddings_from_loader, extract_raw_embeddings_from_loader

# ── args ──────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--run-dir",    required=True, type=Path,
                help="Path to training_seed_N dir (outputs written here)")
ap.add_argument("--checkpoint", default=None, type=Path,
                help="Override checkpoint path (default: run_dir/byol_model_best.pt). "
                     "Useful when reusing a sw=0.0 model for a different f-label run.")
ap.add_argument("--data-dir",  default="data/preprocessed/lotss", type=Path,
                help="Dir with images_filtered.npy and labels_filtered.npy")
ap.add_argument("--splits-dir", required=True, type=Path,
                help="Dir containing cross_val_K/ subdirs (outputs/data_splits/<seed>)")
ap.add_argument("--f-label",   default=0.1, type=float,
                help="Label fraction used when saving split indices (default: 0.1)")
ap.add_argument("--augmentation", default="quart_ext",
                help="Augmentation profile (default: quart_ext)")
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                help="Which fold indices to process (default: 0 1 2 3 4)")
ap.add_argument("--no-cv", action="store_true",
                help="Run trained without --cross-val: --run-dir and --splits-dir "
                     "are used directly (no cross_val_<i> subdir), single pass "
                     "instead of a fold loop. Overrides --folds.")
ap.add_argument("--batch-size", type=int, default=256)
ap.add_argument("--workers",    type=int, default=4)
ap.add_argument("--force",      action="store_true",
                help="Re-extract even if output files already exist")
ap.add_argument("--k-views", type=int, default=0,
                help="If >0, also extract K reproducible augmented views of the "
                     "labelled TRAINING set (quart_ext applied, encoder in eval "
                     "mode) as labelled_train_{projections,encodings}_aug.npy, "
                     "shape (K, N_train, D). Default 0 = off, no behaviour change.")
ap.add_argument("--aug-seed-base", type=int, default=0,
                help="Base seed for the K augmented views: view k is seeded with "
                     "aug_seed_base + k, for reproducibility (default: 0).")
ap.add_argument("--byol-subdir-name", default="byol",
                help="Name of the data/<name>/ subdir to read/write under each "
                     "fold dir (default: 'byol', i.e. data/byol/ -- unchanged "
                     "behaviour). Override (e.g. 'byol_preciseBN') to extract into "
                     "a sibling dir without touching the existing data/byol/ "
                     "arrays -- see scripts/recalibrate_bn.py.")
args = ap.parse_args()

# ── device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── load data ─────────────────────────────────────────────────────────────────
images_path = args.data_dir / "images_filtered.npy"
labels_path = args.data_dir / "labels_filtered.npy"
print(f"Loading images from {images_path} ...")
images = np.load(images_path).astype(np.float32) / 255.0
labels = np.load(labels_path)
print(f"  images: {images.shape}  labels: {labels.shape}")

# ── augmentation (same as training) ──────────────────────────────────────────
aug = get_augmentation(args.augmentation)

# ── determine checkpoint mode ─────────────────────────────────────────────────
# Single checkpoint: trained without --cross-val (e.g. sw=0.0_f0.1)
# Per-fold checkpoints: trained with --cross-val (sw>0 runs); checkpoint lives
#   at run_dir/cross_val_K/byol_model_best.pt, loaded fresh for each fold.
_shared_ckpt_path = args.checkpoint if args.checkpoint else args.run_dir / "byol_model_best.pt"
_per_fold_mode = not _shared_ckpt_path.exists()

if _per_fold_mode:
    print(f"\nPer-fold checkpoint mode (no shared {_shared_ckpt_path.name} found).")
    model = None  # loaded per fold below
else:
    print(f"\nLoading model from {_shared_ckpt_path} ...")
    ckpt = torch.load(_shared_ckpt_path, map_location="cpu")
    cfg  = ckpt["config"]
    model_type     = cfg["model_type"]
    projection_dim = cfg["projection_dim"]
    hidden_dim     = cfg["hidden_dim"]
    projector_type = cfg.get("projector", "mlp")
    print(f"  model_type={model_type}  projection_dim={projection_dim}  "
          f"hidden_dim={hidden_dim}  projector={projector_type}")
    if model_type == "efficientnet-b0":
        model = BYOLEfficientNetB0(
            projection_dim=projection_dim,
            hidden_dim=hidden_dim,
            bn_momentum=0.1,
            feature_compression_mode=projector_type,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}. "
                         "Add the appropriate branch from train_byol.py.")
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    print("  Model loaded OK.")

# ── f_label string for index filenames ───────────────────────────────────────
f_val = args.f_label
f_str = str(int(f_val)) if f_val == int(f_val) else str(f_val)


def _make_loader(img_subset, seed=None):
    """DataLoader for a subset of images. x1 (clean) and x1_trans (quart_ext
    augmented) are both produced per sample by UnlabelledBYOLDataset; callers
    pick which one to feed the model via use_augmented= on the extract_* fns.

    seed: if given, the DataLoader gets its own torch.Generator seeded with
    it. PyTorch derives each worker's RNG seed (base_seed + worker_id) from
    this generator, and the quart_ext transforms (GaussianNoise,
    IntensityScaling, QuarterTurnRotation — see suplat/data/augmentations.py)
    all draw from torch's RNG, so this is what makes a given view's
    augmentation reproducible even with num_workers > 0.
    """
    ds = UnlabelledBYOLDataset(img_subset, transform=aug)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=(device.type == "cuda"),
                      generator=generator)


# ── per-fold extraction ───────────────────────────────────────────────────────
for fold_idx in ([None] if args.no_cv else args.folds):
    print(f"\n{'='*60}")
    print("FLAT (--no-cv)" if args.no_cv else f"FOLD {fold_idx}")
    print(f"{'='*60}")

    fold_dir    = args.run_dir if args.no_cv else args.run_dir / f"cross_val_{fold_idx}"
    byol_dir    = fold_dir / "data" / args.byol_subdir_name

    if _per_fold_mode:
        ckpt_path = fold_dir / "byol_model_best.pt"
        print(f"  Loading fold checkpoint: {ckpt_path} ...")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg  = ckpt["config"]
        model_type     = cfg["model_type"]
        projection_dim = cfg["projection_dim"]
        hidden_dim     = cfg["hidden_dim"]
        projector_type = cfg.get("projector", "mlp")
        print(f"  model_type={model_type}  projection_dim={projection_dim}  "
              f"hidden_dim={hidden_dim}  projector={projector_type}")
        if model_type == "efficientnet-b0":
            model = BYOLEfficientNetB0(
                projection_dim=projection_dim,
                hidden_dim=hidden_dim,
                bn_momentum=0.1,
                feature_compression_mode=projector_type,
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}.")
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        model.eval()
        print("  Model loaded OK.")
    splits_dir  = args.splits_dir if args.no_cv else args.splits_dir / f"cross_val_{fold_idx}"

    out_lab  = byol_dir / "labelled_train_projections.npy"
    out_test = byol_dir / "test_projections.npy"
    out_unlab = byol_dir / "unlabelled_train_projections.npy"

    # "Clean" here means the plain (unaugmented) projections/encodings
    # extracted below. --k-views adds a *separate* augmented-views output
    # (labelled_train_*_aug.npy), which has its own independent existence
    # check further down — so we can no longer just `continue` the whole
    # fold when the clean files exist; we still need lab_idx/test_idx etc.
    # to (re)compute the augmented views even if clean extraction is skipped.
    clean_already_done = out_lab.exists() and out_test.exists()
    if not args.force and clean_already_done:
        print(f"  Clean extraction already done — skipping "
              f"(use --force to re-extract; any requested --k-views augmented "
              f"views are still checked/computed below).")
    else:
        clean_already_done = False  # --force: redo clean extraction regardless

    # Verify splits exist. Needed both for the clean extraction below and for
    # the augmented-view block, since both start from the same lab_idx/test_idx.
    lab_idx_path   = splits_dir / f"labelled_train_idx_f{f_str}.npy"
    unlab_idx_path = splits_dir / f"unlabelled_train_idx_f{f_str}.npy"
    test_idx_path  = splits_dir / "test_idx.npy"
    for p in [lab_idx_path, unlab_idx_path, test_idx_path]:
        if not p.exists():
            print(f"  ERROR: missing split file: {p}")
            sys.exit(1)

    lab_idx   = np.load(lab_idx_path)
    unlab_idx = np.load(unlab_idx_path)
    test_idx  = np.load(test_idx_path)

    print(f"  labelled train: {len(lab_idx)}  "
          f"unlabelled train: {len(unlab_idx)}  "
          f"test: {len(test_idx)}")

    byol_dir.mkdir(parents=True, exist_ok=True)

    # ── dataset-level index arrays used to build each loader ─────────────────
    # Saved next to the corresponding *_projections.npy / *_encodings.npy so
    # row i of those arrays can always be traced back to images[idx[i]].
    # Cheap to (re)write unconditionally, regardless of --force/skip state.
    np.save(byol_dir / "train_index.npy", lab_idx)
    np.save(byol_dir / "test_index.npy",  test_idx)
    if len(unlab_idx) > 0:
        np.save(byol_dir / "unlabelled_index.npy", unlab_idx)

    if not clean_already_done:
        # ── labelled train projections ────────────────────────────────────────
        print("  Extracting labelled train projections ...")
        lab_loader = _make_loader(images[lab_idx])
        lab_proj   = extract_embeddings_from_loader(model, lab_loader, model_type, device)
        np.save(out_lab, lab_proj)
        print(f"    Saved {lab_proj.shape} → {out_lab}")

        # ── test projections ──────────────────────────────────────────────────
        print("  Extracting test projections ...")
        test_loader = _make_loader(images[test_idx])
        test_proj   = extract_embeddings_from_loader(model, test_loader, model_type, device)
        np.save(out_test, test_proj)
        print(f"    Saved {test_proj.shape} → {out_test}")

        # ── unlabelled train projections ────────────────────────────────────────
        if len(unlab_idx) == 0:
            print("  Skipping unlabelled train projections (f_label=1.0, no unlabelled sources).")
        else:
            print("  Extracting unlabelled train projections ...")
            unlab_loader = _make_loader(images[unlab_idx])
            unlab_proj   = extract_embeddings_from_loader(model, unlab_loader, model_type, device)
            np.save(out_unlab, unlab_proj)
            print(f"    Saved {unlab_proj.shape} → {out_unlab}")

        # ── also save raw encodings (before projector) ──────────────────────────
        enc_lab_path   = byol_dir / "labelled_train_encodings.npy"
        enc_test_path  = byol_dir / "test_encodings.npy"
        enc_unlab_path = byol_dir / "unlabelled_train_encodings.npy"
        if args.force or not enc_lab_path.exists():
            print("  Extracting labelled train encodings ...")
            enc_lab = extract_raw_embeddings_from_loader(model, lab_loader, device)
            np.save(enc_lab_path, enc_lab)
            print(f"    Saved {enc_lab.shape} → {enc_lab_path}")
        if args.force or not enc_test_path.exists():
            print("  Extracting test encodings ...")
            enc_test = extract_raw_embeddings_from_loader(model, test_loader, device)
            np.save(enc_test_path, enc_test)
            print(f"    Saved {enc_test.shape} → {enc_test_path}")
        if len(unlab_idx) > 0 and (args.force or not enc_unlab_path.exists()):
            print("  Extracting unlabelled train encodings ...")
            enc_unlab = extract_raw_embeddings_from_loader(model, unlab_loader, device)
            np.save(enc_unlab_path, enc_unlab)
            print(f"    Saved {enc_unlab.shape} → {enc_unlab_path}")

    # ── K augmented views of the labelled TRAINING set only ───────────────────
    # Independent of the clean extraction above: has its own existence check
    # (aug_proj_path/aug_enc_path), so it still runs when clean files already
    # existed and --force was NOT passed — and is itself skipped only when
    # the _aug files are already there. Default --k-views 0 skips this whole
    # block, so default behaviour is completely unchanged.
    if args.k_views > 0:
        # Augmentation name goes in the filename (aug-<augmentation>) so views
        # drawn from different pipelines (e.g. quart_ext vs quart_ext_nonoise)
        # never overwrite each other under the same byol_dir.
        aug_proj_path = byol_dir / f"labelled_train_projections_aug-{args.augmentation}.npy"
        aug_enc_path  = byol_dir / f"labelled_train_encodings_aug-{args.augmentation}.npy"

        if not args.force and aug_proj_path.exists() and aug_enc_path.exists():
            print(f"  Augmented views already done — skipping (use --force to recompute).")
        else:
            n_train     = len(lab_idx)
            encoder_dim = cfg.get("encoder_dim", 1280)  # 1280 for efficientnet-b0
            aug_proj = np.empty((args.k_views, n_train, projection_dim), dtype=np.float32)
            aug_enc  = np.empty((args.k_views, n_train, encoder_dim),   dtype=np.float32)

            for k in range(args.k_views):
                # Reproducible per-view seeding, including worker seeding:
                # - torch.manual_seed(seed_k) covers num_workers=0, where the
                #   quart_ext transforms run in-process off the global RNG.
                # - the DataLoader's own generator= (set in _make_loader via
                #   seed=seed_k) covers num_workers>0: PyTorch draws a
                #   base_seed from that generator and reseeds each worker's
                #   RNG with base_seed+worker_id, which is what the transforms'
                #   torch.rand/randn/randint calls draw from in that process.
                # Both are needed because GaussianNoise/IntensityScaling/
                # QuarterTurnRotation (suplat/data/augmentations.py) and
                # torchvision's RandomResizedCrop/flips all use torch's RNG,
                # never Python's random or numpy.random.
                seed_k = args.aug_seed_base + k
                torch.manual_seed(seed_k)
                print(f"  Extracting augmented view {k + 1}/{args.k_views} (seed={seed_k}) ...")
                view_loader = _make_loader(images[lab_idx], seed=seed_k)
                # use_augmented=True: run the model on x1_trans, not x1 (see
                # extract_embeddings_from_loader / extract_raw_embeddings_from_loader
                # in suplat/trainer/trainer.py). model.eval() is set inside both.
                aug_proj[k] = extract_embeddings_from_loader(
                    model, view_loader, model_type, device, use_augmented=True)
                aug_enc[k] = extract_raw_embeddings_from_loader(
                    model, view_loader, device, use_augmented=True)

            np.save(aug_proj_path, aug_proj)
            np.save(aug_enc_path,  aug_enc)
            print(f"    Saved {aug_proj.shape} → {aug_proj_path}")
            print(f"    Saved {aug_enc.shape} → {aug_enc_path}")

print(f"\nDone.")
