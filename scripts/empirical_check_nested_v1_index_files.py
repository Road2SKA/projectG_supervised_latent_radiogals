"""empirical_check_nested_v1_index_files.py — empirical companion to
jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh's
"Gap A" fix (copying outputs/data_splits/2/cross_val_<i>/
labelled_train_idx_f{f}.npy -> that run's train_index.npy, etc.), which was
justified purely by a code-reading proof (train_byol.py's own embeddings
dump is written in the same row order as its own lab_idx, see that job's
header comment). This re-encodes a small sample of REAL images through the
REAL checkpoint and checks the result against the stored embedding row the
(now-fixed) index file says it should be -- an actual data-level check,
not just a logic proof.

Picks ONE representative backbone per fold (sw=1, f=1 -- arbitrary among
the 65 Gap-A-fixed backbones, but the fix mechanism is identical across all
65, so one per fold exercises the same code path every other (sw, f) in
that fold shares) and ~20 images from that backbone's own labelled_train
pool. Re-runs them through byol_model_best.pt (eval mode, no grad) via the
SAME extract_embeddings_from_loader/extract_raw_embeddings_from_loader
functions scripts/extract_cv_projections.py itself uses, then compares
against the stored labelled_train_{projections,encodings}.npy row located
via train_index.npy.

Must be run AFTER jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh
(needs train_index.npy to exist).

NOTE on tolerance: a first version of this check used a blunt elementwise
np.allclose(atol=1e-5) and found ~1e-4-1e-3 max-abs-diff "mismatches" on
every fold. Diagnosed before concluding anything: the claimed row is the
UNIQUE nearest neighbour (by L2 distance, over the full ~4-6k-row
projections array) of the freshly re-encoded embedding in every case, by
3-4 orders of magnitude over the second-closest candidate (e.g. fold 0
sample 0: distance to claimed row 0.00033 vs 1.647 to the next-closest row
-- embedding norms are ~3, so the claimed-row distance is a ~0.01% relative
error). That rules out an index-mapping bug (a wrong row would be some
unrelated, ~O(1) distance away, not uniquely and overwhelmingly closest)
and is consistent with ordinary GPU floating-point non-determinism in eval
mode (non-deterministic cuDNN conv kernels across separate process
launches; torch.use_deterministic_algorithms was never set). The actual
check below is therefore "claimed row is the nearest neighbour, by a wide
margin" -- not a bitwise/elementwise tolerance.

Usage:
    python scripts/empirical_check_nested_v1_index_files.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.data_samplers import UnlabelledBYOLDataset
from suplat.models.byol_models import BYOLEfficientNetB0
from suplat.trainer.trainer import extract_embeddings_from_loader, extract_raw_embeddings_from_loader

PERSIST = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
SCORING_DIR = PERSIST / "outputs/hyperparameter_tuning_nested_seed2/scoring"
NESTED_V1_ROOT = PERSIST / "outputs/byol_runs_nested_v1/byol_runs"
DATA_DIR = PERSIST / "data/preprocessed/lotss" if (PERSIST / "data/preprocessed/lotss").exists() \
    else Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")

FOLDS = [0, 1, 2, 3, 4]
SW_CHECK = "1"  # representative sw value (sw=1, f=1) -- see module docstring
N_SAMPLE = 20
RNG_SEED = 42
NEAREST_NEIGHBOUR_MARGIN = 10  # claimed row's distance must beat the 2nd-closest by >= this factor


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    images = np.load(DATA_DIR / "images_filtered.npy").astype(np.float32) / 255.0

    all_ok = True
    for fold in FOLDS:
        with open(SCORING_DIR / f"selection_v1_fold{fold}.json") as fh:
            config = json.load(fh)["selected_config"]

        run_dir = NESTED_V1_ROOT / f"{config}_sw{SW_CHECK}_f1" / "data_seed_2" / "training_seed_2" / f"cross_val_{fold}"
        byol_dir = run_dir / "data" / "byol"
        train_index_path = byol_dir / "train_index.npy"

        if not train_index_path.exists():
            print(f"fold {fold}: {train_index_path} missing -- run "
                  "sbatch_fix_nested_v1_index_files.sh first. SKIPPING.")
            all_ok = False
            continue

        ckpt = torch.load(run_dir / "byol_model_best.pt", map_location="cpu")
        cfg = ckpt["config"]
        model = BYOLEfficientNetB0(
            projection_dim=cfg["projection_dim"], hidden_dim=cfg["hidden_dim"],
            bn_momentum=0.1, feature_compression_mode=cfg.get("projector", "mlp"),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device).eval()

        train_index = np.load(train_index_path)
        index_to_row = {int(idx): row for row, idx in enumerate(train_index)}
        stored_proj = np.load(byol_dir / "labelled_train_projections.npy")
        stored_enc = np.load(byol_dir / "labelled_train_encodings.npy")

        rng = np.random.default_rng(RNG_SEED)
        n = min(N_SAMPLE, len(train_index))
        sample_dataset_idx = rng.choice(train_index, size=n, replace=False)

        img_subset = images[sample_dataset_idx]
        ds = UnlabelledBYOLDataset(img_subset, transform=None)
        loader = DataLoader(ds, batch_size=n, shuffle=False, num_workers=0)

        fresh_proj = extract_embeddings_from_loader(model, loader, "efficientnet-b0", device)
        fresh_enc = extract_raw_embeddings_from_loader(model, loader, device)

        rows = np.array([index_to_row[int(i)] for i in sample_dataset_idx])

        # Nearest-neighbour check (see module docstring for why this, not a
        # blunt elementwise tolerance): the claimed row must be the closest
        # match over the WHOLE stored array, by a wide margin over the
        # second-closest -- not just "close enough" by some absolute cutoff.
        fold_ok = True
        for i in range(n):
            claimed_row = rows[i]
            dists = np.linalg.norm(stored_proj - fresh_proj[i], axis=1)
            order = np.argsort(dists)
            nearest_row = order[0]
            margin = dists[order[1]] / max(dists[nearest_row], 1e-12)
            sample_ok = nearest_row == claimed_row and margin > NEAREST_NEIGHBOUR_MARGIN
            if not sample_ok:
                fold_ok = False
                print(f"  sample {i} (dataset_idx={sample_dataset_idx[i]}): FAIL -- "
                      f"claimed_row={claimed_row} nearest_row={nearest_row} "
                      f"dist_to_claimed={dists[claimed_row]:.5f} margin={margin:.1f}x")

        enc_dist = np.linalg.norm(fresh_enc - stored_enc[rows], axis=1)
        proj_dist = np.linalg.norm(fresh_proj - stored_proj[rows], axis=1)
        status = "OK" if fold_ok else "MISMATCH"
        print(f"fold {fold} (config={config}, run_dir={run_dir}): n={n}  "
              f"claimed row is nearest neighbour for all samples: {fold_ok}  "
              f"(max proj dist to claimed {proj_dist.max():.2e}, "
              f"max enc dist to claimed {enc_dist.max():.2e})  -> {status}")

        if not fold_ok:
            all_ok = False

    if not all_ok:
        print("\nAt least one fold FAILED the empirical check.")
        sys.exit(1)
    print(f"\nAll {len(FOLDS)} folds: every freshly re-encoded image's nearest stored "
          "row (by a wide margin) is exactly the row the Gap-A-fixed index files "
          "say it should be.")


if __name__ == "__main__":
    main()
