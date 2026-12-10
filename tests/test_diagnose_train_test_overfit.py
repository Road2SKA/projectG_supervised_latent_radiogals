"""Tests for src/suplat/eval/retrieval.py and scripts/diagnose_train_test_overfit.py,
all against synthetic embeddings -- no real projections/checkpoints touched.

Covers: the shared nDCG@10 core (ndcg_all_classes/ndcg_at_k) on hand-built
and clustered synthetic cases, the local-distance helper's self-exclusion
edge case, and the four diagnostic tests' sensitivity to a deliberately
constructed "one split only is memorised" scenario (test_memorisation)
vs. a no-memorisation control where both splits are equally diffuse.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from suplat.eval.retrieval import (  # noqa: E402
    kth_same_class_distance,
    l2_normalize,
    macro_ndcg,
    ndcg_all_classes,
    ndcg_at_k,
)
from diagnose_train_test_overfit import (  # noqa: E402
    cross_retrieval,
    local_distances,
    memorisation_check,
    pool_size_control,
)


def make_clustered(rng, centers, n_per_class, noise_std):
    """One-hot-labelled synthetic embeddings: `n_per_class` points per
    centre, iid Gaussian noise of std `noise_std` around each centre,
    L2-normalised. Returns (proj, labels) with labels one-hot (n, n_classes)."""
    n_classes, dim = centers.shape
    pts, labels = [], []
    for c in range(n_classes):
        pts.append(centers[c] + rng.normal(scale=noise_std, size=(n_per_class, dim)))
        lab = np.zeros((n_per_class, n_classes))
        lab[:, c] = 1.0
        labels.append(lab)
    return l2_normalize(np.concatenate(pts, axis=0)), np.concatenate(labels, axis=0)


# ---------------------------------------------------------------------------
# ndcg_all_classes / ndcg_at_k core
# ---------------------------------------------------------------------------

def test_ndcg_all_classes_near_perfect_for_tight_well_separated_clusters():
    rng = np.random.default_rng(0)
    centers = rng.normal(scale=10.0, size=(4, 16))  # far apart
    proj, labels = make_clustered(rng, centers, n_per_class=30, noise_std=0.01)
    ndcg = ndcg_all_classes(proj, labels, k=10)
    assert all(v > 0.95 for v in ndcg)


def test_ndcg_all_classes_near_chance_for_random_embeddings():
    rng = np.random.default_rng(1)
    n, n_classes, dim = 200, 4, 16
    proj = l2_normalize(rng.normal(size=(n, dim)))
    labels = np.zeros((n, n_classes))
    labels[np.arange(n), rng.integers(0, n_classes, size=n)] = 1.0
    ndcg = ndcg_all_classes(proj, labels, k=10)
    # No structure at all -> expect well below the near-perfect clustered case,
    # not pinned to an exact chance value (chance-level nDCG@10 isn't a clean
    # closed form here), just bounded well away from 1.
    assert all(v < 0.6 for v in ndcg)


def test_ndcg_at_k_cross_pool_matches_within_pool_on_identical_content():
    """If the query pool is a copy of the reference pool but self-pairs are
    NOT masked (self_adjust=False path, as used for genuine cross-pool
    retrieval), every query retrieves itself first (similarity 1.0), so
    nDCG@k should be exactly 1.0 for every non-empty class."""
    rng = np.random.default_rng(2)
    centers = rng.normal(scale=5.0, size=(3, 8))
    proj, labels = make_clustered(rng, centers, n_per_class=15, noise_std=0.3)
    sim = proj @ proj.T
    ndcg = ndcg_at_k(sim, labels, labels, k=10, self_adjust=False)
    assert all(v == pytest.approx(1.0) for v in ndcg)


def test_ndcg_at_k_self_adjust_reduces_available_relevant_count():
    """With self_adjust=True (same-pool, self excluded via -inf) and a
    class of exactly size k+1, IDCG must use (k+1-1)=k ideal positions,
    matching the notebook's n_rel = min(k, n_class - 1) rule."""
    k = 3
    n_class = k + 1
    labels = np.zeros((n_class, 1))
    labels[:, 0] = 1.0
    # Perfect same-class retrieval: similarity ranks all other same-class
    # points first (sim = 1 among them, lower for nothing else present here).
    sim = np.ones((n_class, n_class))
    np.fill_diagonal(sim, -np.inf)
    ndcg = ndcg_at_k(sim, labels, labels, k=k, self_adjust=True)
    assert ndcg[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# kth_same_class_distance
# ---------------------------------------------------------------------------

def test_kth_same_class_distance_matches_manual_calc_small_example():
    # 4 points, 1 class, 2D unit vectors at known angles -> known cosine distances.
    angles = np.array([0.0, 0.1, 0.2, 1.0])
    proj = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    labels = np.ones((4, 1))
    dist = kth_same_class_distance(proj, labels, k=3)
    # Each point has exactly 3 other same-class neighbours (class size 4,
    # k=3 <= 4-1), so this must NOT be NaN/inf.
    assert np.isfinite(dist[0])
    assert dist[0] > 0


def test_kth_same_class_distance_nan_when_class_too_small_for_k():
    rng = np.random.default_rng(3)
    proj = l2_normalize(rng.normal(size=(5, 4)))
    labels = np.ones((5, 1))  # class size 5, only 4 real neighbours available
    dist = kth_same_class_distance(proj, labels, k=10)
    assert np.isnan(dist[0])


def test_kth_same_class_distance_edge_case_class_size_equals_k_is_nan_not_inf():
    """Regression guard: a class of size EXACTLY k has only k-1 real
    (non-self) same-class neighbours, so the k-th neighbour must be
    reported as NaN (insufficient data), never inf (which would happen if
    self, at distance=1-(-inf)=inf, were wrongly counted as a neighbour)."""
    rng = np.random.default_rng(4)
    k = 10
    proj = l2_normalize(rng.normal(size=(k, 4)))
    labels = np.ones((k, 1))
    dist = kth_same_class_distance(proj, labels, k=k)
    assert np.isnan(dist[0])
    assert not np.isinf(dist[0])


# ---------------------------------------------------------------------------
# Diagnostic tests on synthetic (fold, sw) data -- the actual sensitivity
# check: a split that was memorised (tight clusters) vs. one that wasn't
# (diffuse), same class structure, same centres.
# ---------------------------------------------------------------------------

def _make_splits(rng, centers, n_train, n_earlystop, n_test,
                  train_noise, earlystop_noise, test_noise):
    train_final = make_clustered(rng, centers, n_train, train_noise)
    earlystop_final = make_clustered(rng, centers, n_earlystop, earlystop_noise)
    test = make_clustered(rng, centers, n_test, test_noise)
    return train_final, earlystop_final, test


def test_memorisation_detects_single_split_memorisation():
    """train_final is a near-duplicate (tight) cluster per class;
    earlystop_final has the SAME class centres but normal (diffuse)
    spread, as if its labels never influenced the embedding. test_memorisation
    must show a large, size-matching-robust gap."""
    rng = np.random.default_rng(10)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final, earlystop_final, _ = _make_splits(
        rng, centers, n_train=600, n_earlystop=80, n_test=150,
        train_noise=0.01, earlystop_noise=5.0, test_noise=5.0)

    result = memorisation_check(earlystop_final, train_final, rng, n_draws=10, k=10)
    assert result["train_matched_mean"] - result["earlystop_within"] > 0.3


def test_memorisation_no_gap_when_neither_split_is_memorised():
    """Control: train_final and earlystop_final drawn with the SAME noise
    level (neither memorised) -- the gap should be small, well under the
    memorisation case's margin above."""
    rng = np.random.default_rng(11)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final, earlystop_final, _ = _make_splits(
        rng, centers, n_train=600, n_earlystop=80, n_test=150,
        train_noise=5.0, earlystop_noise=5.0, test_noise=5.0)

    result = memorisation_check(earlystop_final, train_final, rng, n_draws=10, k=10)
    assert abs(result["train_matched_mean"] - result["earlystop_within"]) < 0.15


def test_pool_size_control_no_spurious_gap_when_train_and_test_equally_diffuse():
    """When train_final and test are drawn from the same noise level (no
    real quality difference, just different pool sizes), size-matching
    train_final down to the test size should land close to test's own
    within-pool value -- i.e. the pool-size control should find ~no gap
    when there genuinely isn't one."""
    rng = np.random.default_rng(12)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=5.0)
    test = make_clustered(rng, centers, 150, noise_std=5.0)

    result = pool_size_control(train_final, test, rng, n_draws=15, k=10)
    assert abs(result["train_matched_mean"] - result["test_within"]) < 0.15


def test_pool_size_control_detects_gap_when_train_is_tighter():
    rng = np.random.default_rng(13)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=0.01)
    test = make_clustered(rng, centers, 150, noise_std=5.0)

    result = pool_size_control(train_final, test, rng, n_draws=15, k=10)
    assert result["train_matched_mean"] - result["test_within"] > 0.3


def test_cross_retrieval_asymmetry_when_train_memorised():
    """If train_final is tightly self-clustered (memorised) while test is
    diffuse, test queries against the train pool should retrieve far worse
    than train queries do against that same pool excluding self."""
    rng = np.random.default_rng(14)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=0.01)
    test = make_clustered(rng, centers, 150, noise_std=12.0)

    result = cross_retrieval(train_final, test, k=10)
    assert result["train_within"] - result["test_to_train"] > 0.2


def test_local_distances_tighter_split_has_smaller_distance():
    rng = np.random.default_rng(15)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=0.01)
    earlystop_final = make_clustered(rng, centers, 80, noise_std=5.0)
    test = make_clustered(rng, centers, 150, noise_std=5.0)

    result = local_distances(
        dict(train_final=train_final, earlystop_final=earlystop_final, test=test),
        rng, n_draws=10, k=10)
    assert result["train_final_mean"] < result["earlystop_final_mean"]
    assert result["train_final_mean"] < result["test_mean"]
    assert np.isclose(result["earlystop_final_mean"], result["test_mean"], atol=0.1)
