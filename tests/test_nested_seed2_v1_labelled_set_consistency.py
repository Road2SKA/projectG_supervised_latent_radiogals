"""Verifies an invariant jobs/sbatch_train_final_backbones_nested_seed2_v1.sh's
own header comment ASSERTS but never independently checks: for every
(fold, f) a byol_runs_nested_v1/ fraction backbone (sw in {0.05, 0.1} x f in
{0.05, 0.1, 0.25, 0.5}, all 5 folds) actually trained at, plus f=1 (checked
unconditionally, independent of sw -- used throughout the whole nested
pipeline, not just the fraction backbones):

  outputs/data_splits/2/cross_val_<fold>/labelled_train_idx_f{f}.npy
    == train_sub_idx_f{f}.npy UNION val_idx_f{f}.npy        (as sets)
    and is DISJOINT from test_idx.npy

labelled_train_idx_f{f}.npy is written/verified by train_byol.py's own
_save_or_verify_split guard (train_byol.py computes its OWN KFold-derived
labelled pool internally, independent of scripts/make_val_split_cv.py) --
that guard only ever checks a FRESH computation against whatever already
exists on disk at write-time, which says nothing about whether
make_val_split_cv.py's train_sub/val split (computed separately, at a
possibly different time, by reading THAT file) still agrees with what's
on disk now. That's exactly the gap this test closes -- it is NOT a
tautology: train_sub_idx_f{f}/val_idx_f{f} are read from disk exactly as
make_val_split_cv.py last wrote them, independent of whatever
labelled_train_idx_f{f}.npy says today.

Per (fold, f) case SKIPS CLEANLY (not a failure) if any of the four split
files, or (for the fraction cases) the matching byol_runs_nested_v1/ run
directory, doesn't exist yet.
"""
import json
from pathlib import Path

import numpy as np
import pytest

PERSIST = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
SPLITS_ROOT = PERSIST / "outputs" / "data_splits" / "2"
NESTED_V1_RUNS = PERSIST / "outputs" / "byol_runs_nested_v1" / "byol_runs"
SCORING_DIR = PERSIST / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"

FOLDS = [0, 1, 2, 3, 4]
FRACTIONS = ["0.05", "0.1", "0.25", "0.5"]
SW_VALUES = ["0.05", "0.1"]


def _selected_config_for_fold(fold):
    path = SCORING_DIR / f"selection_v1_fold{fold}.json"
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)["selected_config"]


def _backbone_cross_val_dir(config, sw, f, fold):
    return (NESTED_V1_RUNS / f"{config}_sw{sw}_f{f}" / "data_seed_2"
            / "training_seed_2" / f"cross_val_{fold}")


def _load_set(path):
    return set(int(x) for x in np.load(path))


def _check_labelled_set_invariant(fold, f):
    """Returns a result dict, or None if the split files aren't on disk
    (caller should skip)."""
    split_dir = SPLITS_ROOT / f"cross_val_{fold}"
    paths = {
        "labelled": split_dir / f"labelled_train_idx_f{f}.npy",
        "train_sub": split_dir / f"train_sub_idx_f{f}.npy",
        "val": split_dir / f"val_idx_f{f}.npy",
        "test": split_dir / "test_idx.npy",
    }
    if not all(p.exists() for p in paths.values()):
        return None

    labelled = _load_set(paths["labelled"])
    train_sub = _load_set(paths["train_sub"])
    val = _load_set(paths["val"])
    test = _load_set(paths["test"])

    union = train_sub | val
    return {
        "fold": fold, "f": f,
        "n_labelled": len(labelled), "n_train_sub": len(train_sub), "n_val": len(val),
        "n_union": len(union),
        "union_minus_labelled": sorted(union - labelled)[:5],
        "labelled_minus_union": sorted(labelled - union)[:5],
        "n_union_minus_labelled": len(union - labelled),
        "n_labelled_minus_union": len(labelled - union),
        "union_equals_labelled": union == labelled,
        "train_sub_val_overlap": len(train_sub & val),
        "n_test": len(test),
        "labelled_test_overlap": len(labelled & test),
    }


def _assert_invariant(result):
    assert result["union_equals_labelled"], (
        f"fold={result['fold']} f={result['f']}: train_sub_idx ∪ val_idx "
        f"(size {result['n_union']} = {result['n_train_sub']} + {result['n_val']} "
        f"- {result['train_sub_val_overlap']} overlap) != labelled_train_idx "
        f"(size {result['n_labelled']}) -- "
        f"{result['n_union_minus_labelled']} in union but not labelled "
        f"(e.g. {result['union_minus_labelled']}), "
        f"{result['n_labelled_minus_union']} in labelled but not union "
        f"(e.g. {result['labelled_minus_union']})"
    )
    assert result["train_sub_val_overlap"] == 0, (
        f"fold={result['fold']} f={result['f']}: train_sub_idx and val_idx "
        f"overlap by {result['train_sub_val_overlap']} sources (should be a "
        "strict partition)"
    )
    assert result["labelled_test_overlap"] == 0, (
        f"fold={result['fold']} f={result['f']}: labelled_train_idx "
        f"(size {result['n_labelled']}) intersects test_idx "
        f"(size {result['n_test']}) by {result['labelled_test_overlap']} sources"
    )


@pytest.mark.parametrize("sw", SW_VALUES)
@pytest.mark.parametrize("f", FRACTIONS)
@pytest.mark.parametrize("fold", FOLDS)
def test_fraction_backbone_labelled_set_consistency(fold, f, sw):
    config = _selected_config_for_fold(fold)
    if config is None:
        pytest.skip(f"fold {fold}: selection_v1_fold{fold}.json not found yet")
    run_dir = _backbone_cross_val_dir(config, sw, f, fold)
    if not run_dir.is_dir():
        pytest.skip(f"fold={fold} sw={sw} f={f}: no backbone run dir at {run_dir}")

    result = _check_labelled_set_invariant(fold, f)
    if result is None:
        pytest.skip(f"fold={fold} f={f}: split files not found under {SPLITS_ROOT / f'cross_val_{fold}'}")
    _assert_invariant(result)


@pytest.mark.parametrize("fold", FOLDS)
def test_f1_labelled_set_consistency(fold):
    result = _check_labelled_set_invariant(fold, "1")
    if result is None:
        pytest.skip(f"fold={fold} f=1: split files not found under {SPLITS_ROOT / f'cross_val_{fold}'}")
    _assert_invariant(result)
