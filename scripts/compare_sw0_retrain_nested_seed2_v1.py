"""compare_sw0_retrain_nested_seed2_v1.py — verify that
jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh's
retrained sw=0.0/f=1 backbone (outputs/byol_runs_nested_v1/) is BIT-IDENTICAL
to whichever backbone outputs/grids_nested_seed2/ (score_nested_seed2.py,
the heads/supervised/knn_rf tuning grids) already used for that fold:
  - fold 0, 3 (lrstep):  outputs/hyperparameter_tuning_nested_seed2/byol_runs/<lrstep>_<timestamp>/
  - fold 1, 2, 4 (lrconst/production): outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/...

Compares, per fold: byol_model_best.pt's full state_dict (torch.equal, every
tensor) and labelled_train_{encodings,projections}.npy /
test_{encodings,projections}.npy (np.array_equal). Exits non-zero and
prints every mismatch found (not just the first) if anything differs --
this is a hard correctness gate for
jobs/byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh, not
an FYI.

Usage:
    python scripts/compare_sw0_retrain_nested_seed2_v1.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

PERSIST = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
SCORING_DIR = PERSIST / "outputs/hyperparameter_tuning_nested_seed2/scoring"
NEW_ROOT = PERSIST / "outputs/byol_runs_nested_v1/byol_runs"
SWEEP_RUNS_ROOT = PERSIST / "outputs/hyperparameter_tuning_nested_seed2/byol_runs"
PROD_BACKBONE_DIR = PERSIST / "outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"
PROD_RUN_NAME = "pd128_qext_v1_wd1e-3_lrconst"

FOLDS = [0, 1, 2, 3, 4]
EMBEDDING_FILES = [
    "labelled_train_encodings.npy", "labelled_train_projections.npy",
    "test_encodings.npy", "test_projections.npy",
]


def selected_config(fold):
    with open(SCORING_DIR / f"selection_v1_fold{fold}.json") as fh:
        return json.load(fh)["selected_config"]


def old_backbone_dir(config, fold):
    if config == PROD_RUN_NAME:
        return PROD_BACKBONE_DIR / f"cross_val_{fold}"
    candidates = sorted(SWEEP_RUNS_ROOT.glob(f"{config}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    return candidates[0] / f"cross_val_{fold}"


def new_backbone_dir(config, fold):
    return NEW_ROOT / f"{config}_sw0.0_f1" / "data_seed_2" / "training_seed_2" / f"cross_val_{fold}"


def compare_state_dicts(old_ckpt_path, new_ckpt_path):
    old_sd = torch.load(old_ckpt_path, map_location="cpu")["model_state_dict"]
    new_sd = torch.load(new_ckpt_path, map_location="cpu")["model_state_dict"]
    problems = []
    if set(old_sd.keys()) != set(new_sd.keys()):
        problems.append(f"state_dict key mismatch: {set(old_sd) ^ set(new_sd)}")
        return problems
    for key in old_sd:
        if not torch.equal(old_sd[key], new_sd[key]):
            max_diff = (old_sd[key].float() - new_sd[key].float()).abs().max().item()
            problems.append(f"tensor {key!r} differs (max abs diff {max_diff})")
    return problems


def compare_embeddings(old_dir, new_dir):
    problems = []
    for fname in EMBEDDING_FILES:
        old_p, new_p = old_dir / "data" / "byol" / fname, new_dir / "data" / "byol" / fname
        if not old_p.exists() or not new_p.exists():
            problems.append(f"{fname}: missing (old exists={old_p.exists()}, new exists={new_p.exists()})")
            continue
        old_arr, new_arr = np.load(old_p), np.load(new_p)
        if old_arr.shape != new_arr.shape:
            problems.append(f"{fname}: shape mismatch {old_arr.shape} vs {new_arr.shape}")
        elif not np.array_equal(old_arr, new_arr):
            max_diff = np.abs(old_arr - new_arr).max()
            problems.append(f"{fname}: values differ (max abs diff {max_diff})")
    return problems


def main():
    all_problems = {}
    for fold in FOLDS:
        config = selected_config(fold)
        old_dir = old_backbone_dir(config, fold)
        new_dir = new_backbone_dir(config, fold)

        if old_dir is None or not old_dir.is_dir():
            all_problems[fold] = [f"old backbone dir not found for config {config!r}"]
            continue
        if not new_dir.is_dir():
            all_problems[fold] = [f"new (retrained) backbone dir not found: {new_dir}"]
            continue

        old_ckpt = old_dir / "byol_model_best.pt"
        new_ckpt = new_dir / "byol_model_best.pt"
        if not old_ckpt.exists() or not new_ckpt.exists():
            all_problems[fold] = [f"checkpoint missing (old exists={old_ckpt.exists()}, new exists={new_ckpt.exists()})"]
            continue

        problems = compare_state_dicts(old_ckpt, new_ckpt)
        problems += compare_embeddings(old_dir, new_dir)

        print(f"fold {fold} (config={config}): old={old_dir}  new={new_dir}")
        if problems:
            all_problems[fold] = problems
            for p in problems:
                print(f"  MISMATCH: {p}")
        else:
            print("  OK -- bit-identical (checkpoint + all 4 embedding files)")

    if all_problems:
        print(f"\n{sum(len(v) for v in all_problems.values())} mismatch(es) across "
              f"{len(all_problems)} fold(s) -- STOP, do not proceed to step 2/3.")
        sys.exit(1)
    print("\nAll 5 folds bit-identical to the backbones the grids used. Safe to proceed.")


if __name__ == "__main__":
    main()
