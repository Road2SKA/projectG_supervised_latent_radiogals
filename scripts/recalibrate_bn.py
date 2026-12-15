"""
recalibrate_bn.py — "precise BN" recalibration for a trained BYOL
checkpoint whose BatchNorm running statistics have drifted away from a
value that matches the learned weights (see the 2026-12-07 collapse
diagnosis: effective rank ~1-8 on the saved eval-mode projection arrays
for ~20% of the nested-CV sw>0 backbones, vs 40-300+ once re-standardized
or run in train() mode on the same checkpoint).

Root cause this fixes (established by direct measurement, not guessed):
every train-mode forward pass through model.online_encoder /
model.online_projector during pretraining updates their BatchNorm running
stats via PyTorch's default EMA (momentum=0.1) -- including the "friend"
loss's forward pass over ONLY the labelled subset of each batch
(scripts/train_byol.py's train_fold(): gated on
`is_labelled.sum() >= 8 and current_supervision_weight > 0`, i.e. gated on
sw being NONZERO, never on its MAGNITUDE -- sw=0.05 exposes BN to this
exactly as much as sw=10). That labelled-only sub-batch is small (worse at
low --f-label, worse again since the labelled-pool-restrict-file fix now
excludes earlystop_final from it too) and not necessarily representative
of the full image population, yet it updates the SAME running statistics
with the SAME momentum weight as the large, representative "aug" pass --
pulling the running average away from the population the weights
actually learned on, since (unlike the loss itself) this update is never
scaled by sw. Train-mode forward passes never notice: they always use the
CURRENT batch's own live statistics, never the drifted running average --
which is exactly why scripts/train_byol.py's own end-of-training
[COLLAPSE CHECK] (computed on a live training batch) never catches this;
only the saved, eval-mode embeddings do.

Fix: no retraining. Reset every BatchNorm module's running stats in
model.online_encoder and model.online_projector (NOT target_encoder/
target_projector -- those are never read by extraction and are left
untouched), switch each to a TRUE cumulative average (momentum=None, the
standard "precise BN" recipe -- torchvision's own
torch.optim.swa_utils.update_bn does the same thing), then run train-mode,
no_grad forward passes over every UNAUGMENTED image already in this
backbone's own self-supervised training pool (train_index.npy u
unlabelled_index.npy u test_index.npy -- whichever exist for this run; no
new images, no labels, nothing beyond what train_byol.py itself already
trained on). Saves a SIBLING checkpoint; never overwrites the original.

Usage:
    python scripts/recalibrate_bn.py \\
        --run-dir outputs/final_byol/byol_runs/<config>_sw<sw>_f<f>[_labelfix]/data_seed_2/training_seed_2 \\
        --fold <k>

Writes:
    <run-dir>/cross_val_<k>/byol_model_best_preciseBN.pt

Does NOT re-extract embeddings itself -- follow with
    python scripts/extract_cv_projections.py --checkpoint <...preciseBN.pt> \\
        --byol-subdir-name byol_preciseBN --force [... same --f-label/--augmentation/
        --k-views/--aug-seed-base this backbone was originally extracted with ...]
to write into a NEW data/byol_preciseBN/ sibling dir, never touching the
existing data/byol/ arrays.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.data_samplers import UnlabelledBYOLDataset
from suplat.models.byol_models import BYOLEfficientNetB0

DEFAULT_DATA_DIR = Path("data/preprocessed/lotss")
_BN_TYPES = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)


def reset_and_enable_cumulative_bn(root_module):
    """Resets every BatchNorm*d module under `root_module` and sets its
    momentum to None, so the next train-mode forward passes accumulate a
    TRUE cumulative average (1/n weighting each batch, not an exponential
    moving average). Returns the list of modules touched."""
    touched = []
    for module in root_module.modules():
        if isinstance(module, _BN_TYPES):
            module.reset_running_stats()
            module.momentum = None
            touched.append(module)
    return touched


def load_pool_dataset_indices(byol_dir):
    """Union of every index file this run's own BYOL pretraining pool is
    made of: train_index.npy (labelled) u unlabelled_index.npy (only for
    f<1 runs) u test_index.npy (test images always entered the self-
    supervised pool, pixels-only -- see train_byol.py's own "Test images
    enter the BYOL training pool by default" comment). No new images, no
    labels -- exactly what this checkpoint was already trained on.

    Only valid for NON-inductive checkpoints (see resolve_recalibration_pool
    below) -- these three index files have no way to represent
    --pool-exclude-file's val/earlystop exclusions, so an --inductive run's
    pool is never reconstructed from them; it reads back its own saved
    pretrain_pool_index.npy instead."""
    parts = []
    for name in ("train_index.npy", "unlabelled_index.npy", "test_index.npy"):
        p = byol_dir / name
        if p.exists():
            parts.append(np.load(p))
    if not parts:
        raise FileNotFoundError(
            f"No index files found under {byol_dir} -- run the Gap-A index fix "
            "first (jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh).")
    return np.unique(np.concatenate(parts))


def resolve_recalibration_pool(cfg, byol_dir):
    """Dataset-level indices to recalibrate BatchNorm over, given this
    checkpoint's own saved config dict and byol_dir.

    --inductive runs (cfg['inductive'] truthy) read the run's own saved
    pretrain_pool_index.npy EXACTLY -- NEVER rebuilt from train_index u
    unlabelled_index u test_index, since that reconstruction has no way to
    know about --pool-exclude-file's val/earlystop exclusions (those
    aren't index-file-shaped the way train/unlabelled/test are). Missing
    pretrain_pool_index.npy is a hard error, not a fallback to rebuilding.

    Non-inductive checkpoints (the key absent entirely -- old checkpoints
    predating --inductive -- or explicitly False) are unchanged from
    before this flag existed: train_index u unlabelled_index u
    test_index, via load_pool_dataset_indices()."""
    if cfg.get("inductive", False):
        pool_path = byol_dir / "pretrain_pool_index.npy"
        if not pool_path.exists():
            raise FileNotFoundError(
                f"Checkpoint config says inductive=True but {pool_path} is missing -- "
                "an inductive run's own saved pretraining pool is required and is "
                "NEVER reconstructed from train_index/unlabelled_index/test_index "
                "(those files can't represent --pool-exclude-file's val/earlystop "
                "exclusions).")
        return np.load(pool_path)
    return load_pool_dataset_indices(byol_dir)


def recalibrate(model, images, pool_idx, batch_size, device, workers=4):
    """Train-mode (no_grad) forward passes of model.online_encoder ->
    model.online_projector over images[pool_idx], unaugmented, to
    accumulate cumulative BN statistics -- caller must have already called
    reset_and_enable_cumulative_bn() on both submodules. Mirrors
    suplat.trainer.trainer.extract_embeddings_from_loader()'s own forward
    call exactly (online_encoder then online_projector), just with the
    model in train() mode instead of eval() so BN actually updates.

    Note: PyTorch's momentum=None cumulative average is a mean over
    BATCHES (1/num_batches_tracked weighting), not a true sample-weighted
    mean -- a ragged last batch (pool size not a multiple of batch_size,
    the normal case) is therefore very slightly over-weighted per-sample.
    Same well-known approximation torchvision's own
    torch.optim.swa_utils.update_bn makes; negligible for a pool of
    thousands against batch_size=512, not specially corrected for here."""
    ds = UnlabelledBYOLDataset(images[pool_idx], transform=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                         num_workers=workers, pin_memory=(device.type == "cuda"))
    model.train()
    n_seen = 0
    with torch.no_grad():
        for x1, _x1_trans, _x2_friend, _ in loader:
            x1 = x1.to(device)
            representation = model.online_encoder(x1)
            model.online_projector(representation)
            n_seen += x1.shape[0]
    model.eval()
    return n_seen


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path,
                     help="training_seed_N dir (same convention as extract_cv_projections.py)")
    ap.add_argument("--fold", required=True, type=int)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, type=Path)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--checkpoint-name", default="byol_model_best.pt",
                     help="Which checkpoint under cross_val_<fold>/ to recalibrate "
                          "(default: byol_model_best.pt).")
    ap.add_argument("--out-name", default="byol_model_best_preciseBN.pt",
                     help="Sibling filename to write (default: "
                          "byol_model_best_preciseBN.pt) -- must differ from "
                          "--checkpoint-name; refuses to overwrite an existing file.")
    args = ap.parse_args()

    fold_dir = args.run_dir / f"cross_val_{args.fold}"
    byol_dir = fold_dir / "data" / "byol"
    ckpt_path = fold_dir / args.checkpoint_name
    out_path = fold_dir / args.out_name
    if out_path == ckpt_path:
        sys.exit(f"ERROR: --out-name must differ from --checkpoint-name (both resolve to {ckpt_path})")
    if out_path.exists():
        sys.exit(f"ERROR: {out_path} already exists -- refusing to overwrite. "
                  "Remove it first if you want to redo this.")
    if not ckpt_path.exists():
        sys.exit(f"ERROR: checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    model = BYOLEfficientNetB0(
        projection_dim=cfg["projection_dim"], hidden_dim=cfg["hidden_dim"],
        bn_momentum=0.1, feature_compression_mode=cfg.get("projector", "mlp"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    # Old checkpoints predate --inductive and have no 'inductive' key at all
    # -- absence means False (unchanged, transductive behaviour).
    inductive = bool(cfg.get("inductive", False))
    pool_idx = resolve_recalibration_pool(cfg, byol_dir)
    _pool_source = "this run's own saved pretrain_pool_index.npy" if inductive \
        else "train_index u unlabelled_index u test_index, as applicable"
    print(f"Checkpoint inductive={inductive}. Self-supervised training pool: "
          f"{len(pool_idx)} images ({_pool_source}).")

    images = np.load(args.data_dir / "images_filtered.npy").astype(np.float32) / 255.0

    touched_enc = reset_and_enable_cumulative_bn(model.online_encoder)
    touched_proj = reset_and_enable_cumulative_bn(model.online_projector)
    print(f"Reset {len(touched_enc)} BatchNorm module(s) in the online encoder and "
          f"{len(touched_proj)} in the online projector to cumulative-average mode "
          "(target_encoder/target_projector untouched -- never read by extraction).")

    n_seen = recalibrate(model, images, pool_idx, args.batch_size, device, args.workers)
    print(f"Recalibration forward pass complete ({n_seen} images).")

    new_ckpt = dict(ckpt)
    new_ckpt["model_state_dict"] = model.state_dict()
    new_ckpt["preciseBN_recalibrated_from"] = str(ckpt_path)
    new_ckpt["preciseBN_pool_size"] = int(len(pool_idx))
    torch.save(new_ckpt, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
