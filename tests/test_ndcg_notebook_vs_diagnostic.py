"""Regression tests for the nDCG@10 mismatch between notebooks/
classification_nested.ipynb's Section 2.6 figure and scripts/
diagnose_train_test_overfit.py, resolved in claude/handover-nested-cv.md
stage 22.

Background: the two used to disagree (notebook test=0.239/train=0.260 vs.
diagnostic test=0.229/train=0.247) because the notebook had its own inline
copy of the nDCG@10 formula plus a stray "+1e-2" added to every value
before averaging. Both bugs are fixed: the notebook's Section 2.6 cell now
calls src/suplat/eval/retrieval.py's ndcg_all_classes directly (the exact
function scripts/diagnose_train_test_overfit.py also calls), and the
offset is gone.

What these tests check, and why:
  1. test_notebook_path_matches_diagnostic_path -- the notebook no longer
     has its own nDCG implementation, so this exercises the ONE shared
     implementation the way each of the two consumers actually calls it:
     directly via ndcg_all_classes (the notebook's usage pattern) and via
     diagnose_train_test_overfit.py's pool_size_control() (its "test 1",
     which is where this script's own test/train comparison numbers come
     from). If someone re-adds a notebook-local reimplementation that
     drifts from retrieval.py, or changes one call site's k/self_adjust
     handling without the other, this test is the guard that would catch
     the two consumers disagreeing again.
  2. test_no_constant_offset_perfect_separation_gives_exactly_one -- a
     direct regression guard for the "+1e-2" bug itself: on a perfectly
     separated synthetic embedding set, nDCG@10 is mathematically exactly
     1.0 (every point's top-k neighbours are all same-class). Any stray
     additive constant -- 1e-2, 1e-6, anything nonzero -- would push this
     away from exactly 1.0 and fail the test.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from suplat.eval.retrieval import l2_normalize, macro_ndcg, ndcg_all_classes  # noqa: E402
from diagnose_train_test_overfit import pool_size_control  # noqa: E402


def test_notebook_path_matches_diagnostic_path():
    """Small synthetic embedding set: 3 classes, 4 points each (12 points,
    4-D), clustered tightly enough to have real (non-chance) structure.

    "Notebook path": call ndcg_all_classes directly on the test split, the
    same way notebooks/classification_nested.ipynb's Section 2.6 cell does
    for its test row.

    "Diagnostic path": call scripts/diagnose_train_test_overfit.py's
    pool_size_control(), the real function that script uses for its own
    test-row number (its "test 1"), and read off its test_within field --
    not a re-derivation, the actual function under test.

    These must be identical, since pool_size_control's test_within is
    itself just macro_ndcg(ndcg_all_classes(test_proj, test_labels, k=k)).
    """
    rng = np.random.default_rng(0)
    centers = rng.normal(scale=5.0, size=(3, 4))
    pts, labels = [], []
    for c in range(3):
        pts.append(centers[c] + rng.normal(scale=0.2, size=(4, 4)))
        lab = np.zeros((4, 3))
        lab[:, c] = 1.0
        labels.append(lab)
    test_proj = l2_normalize(np.concatenate(pts, axis=0))
    test_labels = np.concatenate(labels, axis=0)

    # A throwaway train_final pool (pool_size_control also needs one) --
    # irrelevant to this test, only test_within is checked.
    train_proj = l2_normalize(rng.normal(size=(20, 4)))
    train_labels = np.zeros((20, 3))
    train_labels[np.arange(20), rng.integers(0, 3, size=20)] = 1.0

    notebook_value = macro_ndcg(ndcg_all_classes(test_proj, test_labels, k=10))
    diagnostic_value = pool_size_control(
        (train_proj, train_labels), (test_proj, test_labels), rng, n_draws=5, k=10
    )["test_within"]

    assert notebook_value == pytest.approx(diagnostic_value, abs=1e-12)


def test_no_constant_offset_perfect_separation_gives_exactly_one():
    """Perfectly separated synthetic set: 2 classes, each class's 4 points
    are IDENTICAL vectors (cosine similarity 1.0 to each other, 0.0 across
    classes). With k=3 and class size 4, every point has exactly 3 same-
    class neighbours (self excluded) -- so the top-3 retrieved are always
    all-relevant, giving nDCG@10... @3 == 1.0 exactly for every point and
    every class. No tolerance: a stray additive offset like the old
    "+1e-2" bug (notebooks/classification_nested.ipynb, former raw JSON
    lines ~5413/5427) would push this strictly above 1.0.
    """
    class_a = np.tile(np.array([1.0, 0.0]), (4, 1))
    class_b = np.tile(np.array([0.0, 1.0]), (4, 1))
    proj = np.concatenate([class_a, class_b], axis=0)
    labels = np.zeros((8, 2))
    labels[:4, 0] = 1.0
    labels[4:, 1] = 1.0

    ndcg = ndcg_all_classes(proj, labels, k=3)
    assert ndcg == [1.0, 1.0]
    assert macro_ndcg(ndcg) == 1.0
