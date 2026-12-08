"""Data-integrity checks on the seed-2 nested-CV splits that
score_nested_seed2.py (and the nested sweep in general) depend on:

  - per fold: train_sub_idx_f1 / val_idx_f1 / test_idx are pairwise disjoint
    (a source scored on val must never also be in that fold's train_sub or
    test; the reused production backbone's test fold must never leak into
    val/train_sub either).
  - across folds: the 5 outer test_idx sets partition the full dataset —
    pairwise disjoint from each other AND their union covers every source
    index exactly once (standard 5-fold CV property).

Runs against the real files under outputs/data_splits/2/ (via the outputs/
symlink to $PERSIST_DIR/outputs) — this is checking the actual split
artifacts the sweep uses, not a synthetic fixture.
"""
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_ROOT = REPO_ROOT / "outputs" / "data_splits" / "2"
LABELS_PATH = REPO_ROOT / "data" / "preprocessed" / "lotss" / "labels_filtered.npy"
FOLDS = [0, 1, 2, 3, 4]
F_LABEL_STR = "1"


def _load_fold(fold):
    fold_dir = SPLITS_ROOT / f"cross_val_{fold}"
    train_sub = np.load(fold_dir / f"train_sub_idx_f{F_LABEL_STR}.npy")
    val       = np.load(fold_dir / f"val_idx_f{F_LABEL_STR}.npy")
    test      = np.load(fold_dir / "test_idx.npy")
    return train_sub, val, test


@pytest.fixture(scope="module")
def fold_splits():
    return {fold: _load_fold(fold) for fold in FOLDS}


def test_splits_dir_exists():
    assert SPLITS_ROOT.is_dir(), f"expected {SPLITS_ROOT} to exist"


@pytest.mark.parametrize("fold", FOLDS)
def test_train_sub_val_test_pairwise_disjoint_within_fold(fold_splits, fold):
    train_sub, val, test = fold_splits[fold]
    train_sub_s, val_s, test_s = set(train_sub.tolist()), set(val.tolist()), set(test.tolist())

    assert train_sub_s.isdisjoint(val_s), f"fold {fold}: train_sub overlaps val"
    assert train_sub_s.isdisjoint(test_s), f"fold {fold}: train_sub overlaps test"
    assert val_s.isdisjoint(test_s), f"fold {fold}: val overlaps test"

    # sanity: no duplicate indices within any one split
    assert len(train_sub) == len(train_sub_s), f"fold {fold}: train_sub has duplicates"
    assert len(val) == len(val_s), f"fold {fold}: val has duplicates"
    assert len(test) == len(test_s), f"fold {fold}: test has duplicates"


def test_test_folds_pairwise_disjoint_across_folds(fold_splits):
    test_sets = {fold: set(fold_splits[fold][2].tolist()) for fold in FOLDS}
    for i in FOLDS:
        for j in FOLDS:
            if i < j:
                assert test_sets[i].isdisjoint(test_sets[j]), f"test folds {i} and {j} overlap"


def test_test_folds_partition_every_source_exactly_once(fold_splits):
    assert LABELS_PATH.is_file(), f"expected {LABELS_PATH} to exist"
    n_total = len(np.load(LABELS_PATH))

    test_sets = [set(fold_splits[fold][2].tolist()) for fold in FOLDS]
    union = set().union(*test_sets)

    assert union == set(range(n_total)), (
        "union of the 5 outer test folds must cover every source index exactly "
        f"once (0..{n_total - 1})"
    )
    assert sum(len(s) for s in test_sets) == n_total, (
        "sizes must sum to n_total -- a mismatch here combined with the union "
        "check above would indicate a source appears in more than one test fold"
    )
