"""Integration checks for scripts/make_earlystop_splits_cv.py's output —
the new train_tuning/earlystop_tuning/train_final/earlystop_final split
files under outputs/data_splits/2/cross_val_<i>/.

Runs against the real generated files (not a synthetic fixture): all sets
pairwise disjoint per (fold, f); tuning's train+early-stop reconstructs
train_sub exactly; final's train+early-stop reconstructs train_sub+val
exactly; test_idx never appears in any of the 4 new sets.
"""
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_ROOT = REPO_ROOT / "outputs" / "data_splits" / "2"
FOLDS = [0, 1, 2, 3, 4]
FRACS = ["0.05", "0.1", "0.25", "0.5", "1"]


def _load(fold, f):
    fold_dir = SPLITS_ROOT / f"cross_val_{fold}"
    return {
        "train_sub":         np.load(fold_dir / f"train_sub_idx_f{f}.npy"),
        "val":                np.load(fold_dir / f"val_idx_f{f}.npy"),
        "test":               np.load(fold_dir / "test_idx.npy"),
        "train_tuning":       np.load(fold_dir / f"train_tuning_idx_f{f}.npy"),
        "earlystop_tuning":   np.load(fold_dir / f"earlystop_tuning_idx_f{f}.npy"),
        "train_final":        np.load(fold_dir / f"train_final_idx_f{f}.npy"),
        "earlystop_final":    np.load(fold_dir / f"earlystop_final_idx_f{f}.npy"),
    }


@pytest.fixture(scope="module")
def all_splits():
    return {(fold, f): _load(fold, f) for fold in FOLDS for f in FRACS}


def test_output_files_exist():
    for fold in FOLDS:
        for f in FRACS:
            fold_dir = SPLITS_ROOT / f"cross_val_{fold}"
            for name in ("train_tuning", "earlystop_tuning", "train_final", "earlystop_final"):
                p = fold_dir / f"{name}_idx_f{f}.npy"
                assert p.is_file(), f"missing {p}"


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("f", FRACS)
def test_tuning_sets_pairwise_disjoint(all_splits, fold, f):
    d = all_splits[(fold, f)]
    tt, et, val, test = (set(d[k].tolist()) for k in
                          ("train_tuning", "earlystop_tuning", "val", "test"))
    assert tt.isdisjoint(et), f"fold{fold} f{f}: train_tuning overlaps earlystop_tuning"
    assert tt.isdisjoint(val), f"fold{fold} f{f}: train_tuning overlaps val (selection)"
    assert tt.isdisjoint(test), f"fold{fold} f{f}: train_tuning overlaps test"
    assert et.isdisjoint(val), f"fold{fold} f{f}: earlystop_tuning overlaps val (selection)"
    assert et.isdisjoint(test), f"fold{fold} f{f}: earlystop_tuning overlaps test"


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("f", FRACS)
def test_final_sets_pairwise_disjoint(all_splits, fold, f):
    d = all_splits[(fold, f)]
    tf, ef, test = (set(d[k].tolist()) for k in ("train_final", "earlystop_final", "test"))
    assert tf.isdisjoint(ef), f"fold{fold} f{f}: train_final overlaps earlystop_final"
    assert tf.isdisjoint(test), f"fold{fold} f{f}: train_final overlaps test"
    assert ef.isdisjoint(test), f"fold{fold} f{f}: earlystop_final overlaps test"


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("f", FRACS)
def test_tuning_train_plus_earlystop_equals_train_sub(all_splits, fold, f):
    d = all_splits[(fold, f)]
    reconstructed = set(d["train_tuning"].tolist()) | set(d["earlystop_tuning"].tolist())
    assert reconstructed == set(d["train_sub"].tolist())
    assert len(d["train_tuning"]) + len(d["earlystop_tuning"]) == len(d["train_sub"])


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("f", FRACS)
def test_final_train_plus_earlystop_equals_train_sub_plus_val(all_splits, fold, f):
    d = all_splits[(fold, f)]
    reconstructed = set(d["train_final"].tolist()) | set(d["earlystop_final"].tolist())
    expected = set(d["train_sub"].tolist()) | set(d["val"].tolist())
    assert reconstructed == expected
    assert len(d["train_final"]) + len(d["earlystop_final"]) == len(expected)


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("f", FRACS)
def test_test_idx_never_included_in_any_new_split(all_splits, fold, f):
    d = all_splits[(fold, f)]
    test = set(d["test"].tolist())
    for name in ("train_tuning", "earlystop_tuning", "train_final", "earlystop_final"):
        assert test.isdisjoint(set(d[name].tolist())), f"fold{fold} f{f}: {name} includes a test index"
