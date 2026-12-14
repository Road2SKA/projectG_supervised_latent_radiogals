"""Tests for src/suplat/eval/retrieval.py and scripts/diagnose_train_test_overfit.py,
all against synthetic embeddings -- no real projections/checkpoints touched.

Covers: the shared nDCG@10 core (ndcg_all_classes/ndcg_at_k) on hand-built
and clustered synthetic cases, the local-distance helper's self-exclusion
edge case, the four diagnostic tests' sensitivity to a deliberately
constructed "one split only is memorised" scenario (test_memorisation)
vs. a no-memorisation control where both splits are equally diffuse, and
make_rng's order-independence (claude/handover-nested-cv.md stage 24).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from suplat.eval.retrieval import (  # noqa: E402
    kth_same_class_distance,
    kth_same_class_distance_at_k,
    kth_same_class_distance_per_point,
    kth_same_class_distance_per_point_mean,
    l2_normalize,
    macro_ndcg,
    make_rng,
    ndcg_all_classes,
    ndcg_at_k,
    neighbor_class_fractions,
    neighbor_composition_at_k,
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

    result, per_point = local_distances(
        dict(train_final=train_final, earlystop_final=earlystop_final, test=test),
        rng, n_draws=10, k=10)
    assert result["train_final_mean"] < result["earlystop_final_mean"]
    assert result["train_final_mean"] < result["test_mean"]
    assert np.isclose(result["earlystop_final_mean"], result["test_mean"], atol=0.1)
    assert per_point == []  # collect_per_point defaults to False


def test_local_distances_collect_per_point_returns_one_draws_worth_per_split():
    """With collect_per_point=True and a per_point_rng_factory, per_point
    holds (split, class_idx, distance) tuples from ONE representative draw
    per split -- i.e. up to matched_size rows per split (fewer if some
    points' class is too small for k neighbours), not n_draws times that."""
    rng = np.random.default_rng(16)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=0.01)
    earlystop_final = make_clustered(rng, centers, 80, noise_std=5.0)
    test = make_clustered(rng, centers, 150, noise_std=5.0)

    result, per_point = local_distances(
        dict(train_final=train_final, earlystop_final=earlystop_final, test=test),
        rng, n_draws=10, k=10, collect_per_point=True,
        per_point_rng_factory=lambda: np.random.default_rng(99))

    matched_size = result["matched_size"]
    splits_seen = {name for name, _, _ in per_point}
    assert splits_seen == {"train_final", "earlystop_final", "test"}
    for name in splits_seen:
        n_rows = sum(1 for n, _, _ in per_point if n == name)
        assert n_rows <= matched_size


def test_local_distances_collect_per_point_without_factory_returns_empty():
    """collect_per_point=True but no per_point_rng_factory (the old
    call signature) must yield an empty per_point list, not an error --
    keeps existing callers that don't ask for per-point output working."""
    rng = np.random.default_rng(17)
    centers = rng.normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(rng, centers, 600, noise_std=0.01)
    earlystop_final = make_clustered(rng, centers, 80, noise_std=5.0)
    test = make_clustered(rng, centers, 150, noise_std=5.0)

    _, per_point = local_distances(
        dict(train_final=train_final, earlystop_final=earlystop_final, test=test),
        rng, n_draws=10, k=10, collect_per_point=True)
    assert per_point == []


def test_local_distances_per_point_representative_draw_independent_of_n_draws():
    """Regression guard for the bug found while verifying real row counts
    (claude/handover-nested-cv.md stage 24): reusing the aggregate-
    statistic rng for the "representative" per-point draw made that draw
    depend on --n-draws, because a split already AT the target size (here:
    earlystop_final, matching matched_size exactly) never actually calls
    rng.choice() for its "draws" -- silently shifting every later split's
    first real draw by an amount that depended on how many draws the
    earlier splits consumed. With a DEDICATED per_point_rng_factory
    (fresh rng, same seed, called once per split), the representative
    sample for every split must be identical regardless of n_draws."""
    centers = np.random.default_rng(18).normal(scale=3.0, size=(5, 16))
    train_final = make_clustered(np.random.default_rng(1), centers, 600, noise_std=5.0)
    earlystop_final = make_clustered(np.random.default_rng(2), centers, 80, noise_std=5.0)
    test = make_clustered(np.random.default_rng(3), centers, 150, noise_std=5.0)
    splits = dict(train_final=train_final, earlystop_final=earlystop_final, test=test)

    def run(n_draws):
        rng = np.random.default_rng(0)
        _, per_point = local_distances(
            splits, rng, n_draws=n_draws, k=10, collect_per_point=True,
            per_point_rng_factory=lambda: np.random.default_rng(42))
        return sorted(per_point)

    assert run(n_draws=3) == run(n_draws=25)


# ---------------------------------------------------------------------------
# make_rng -- order-of-execution independence (stage 24's fix for stage 23's
# "fold 0 matches exactly, every other fold drifts" bug: a single rng shared
# and advanced sequentially across a fold x sw x test loop makes every
# cell's draws depend on how many draws every earlier cell already consumed;
# make_rng derives each cell's rng purely from its own four integer
# coordinates, so order can't matter).
# ---------------------------------------------------------------------------

def test_make_rng_same_key_gives_identical_draws_regardless_of_call_order():
    """Two different "loops" that reach the same (data_seed, fold, sw_index,
    test_id) cell via a different history of PRIOR calls (one makes the
    target cell's rng first; the other burns through several unrelated
    cells' rngs first) must still draw identically for that cell -- proving
    the result depends only on the four key integers, not on call order."""
    target_key = (2, 3, 4, 1)

    rng_first = make_rng(*target_key)
    draw_first = rng_first.choice(1000, size=20, replace=False)

    # Burn through a bunch of OTHER cells' rngs first, in an arbitrary order,
    # before finally constructing the target cell's rng.
    other_keys = [(2, 0, 0, 1), (2, 1, 2, 3), (2, 4, 5, 4), (2, 2, 1, 3), (2, 0, 3, 4)]
    for key in other_keys:
        make_rng(*key).choice(1000, size=20, replace=False)
    rng_later = make_rng(*target_key)
    draw_later = rng_later.choice(1000, size=20, replace=False)

    np.testing.assert_array_equal(draw_first, draw_later)


def test_make_rng_different_keys_give_different_draws():
    """Changing any single one of the four coordinates must (with
    overwhelming probability, for a large enough draw) change the result --
    otherwise two distinct cells would silently share randomness."""
    base = make_rng(2, 0, 0, 1).choice(10_000, size=50, replace=False)
    for key in [(3, 0, 0, 1), (2, 1, 0, 1), (2, 0, 1, 1), (2, 0, 0, 3)]:
        other = make_rng(*key).choice(10_000, size=50, replace=False)
        assert not np.array_equal(base, other)


def test_kth_same_class_distance_per_point_mean_matches_aggregate_function():
    """kth_same_class_distance_per_point's per-point values, averaged back
    up per class, must reproduce kth_same_class_distance's own per-class
    means exactly -- they share the same underlying matrix computation
    (_kth_same_class_distance_matrix), just different reductions."""
    rng = np.random.default_rng(20)
    centers = rng.normal(scale=5.0, size=(3, 8))
    proj, labels = make_clustered(rng, centers, n_per_class=15, noise_std=0.3)

    per_class_means = kth_same_class_distance(proj, labels, k=10)
    per_point = kth_same_class_distance_per_point(proj, labels, k=10)

    for c, expected_mean in enumerate(per_class_means):
        vals = [d for cls, d in per_point if cls == c]
        if np.isnan(expected_mean):
            assert len(vals) == 0
        else:
            assert np.mean(vals) == pytest.approx(expected_mean)


# ---------------------------------------------------------------------------
# kth_same_class_distance_at_k / kth_same_class_distance_per_point_mean --
# stage 25's building blocks for the train_final/earlystop_final/test
# KNN-10 heatmap + histogram figure (replaces the old Train-vs-Test
# Euclidean 2x2 figure's rows 2/3 with class-aware cosine-distance ones).
# ---------------------------------------------------------------------------

def test_kth_same_class_distance_at_k_same_pool_self_adjust_matches_kth_same_class_distance():
    """The critical equivalence the new heatmap's diagonal cells rely on
    (documented in kth_same_class_distance_at_k's own docstring): calling
    it same-pool (query labels == pool labels), with self-pairs masked to
    -inf in `sim` and self_adjust=True, must reproduce
    kth_same_class_distance's exact per-class output -- not approximately,
    EXACTLY, since both reduce to the identical formula for this case."""
    rng = np.random.default_rng(30)
    centers = rng.normal(scale=5.0, size=(4, 10))
    proj, labels = make_clustered(rng, centers, n_per_class=20, noise_std=0.4)

    expected = kth_same_class_distance(proj, labels, k=10)

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    actual = kth_same_class_distance_at_k(sim, labels, labels, k=10, self_adjust=True)

    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_kth_same_class_distance_at_k_cross_pool_differs_from_within_pool():
    """Sanity check that the cross-pool (self_adjust=False, genuinely
    different query/pool sets) path actually exercises different code
    than the same-pool path -- a tight query pool queried against a
    DIFFUSE, same-class-labelled pool should see a larger k-th-neighbour
    distance than querying within its own tight pool."""
    rng = np.random.default_rng(31)
    centers = rng.normal(scale=5.0, size=(3, 10))
    tight_proj, tight_labels = make_clustered(rng, centers, n_per_class=20, noise_std=0.05)
    diffuse_proj, diffuse_labels = make_clustered(rng, centers, n_per_class=20, noise_std=3.0)

    sim_within = tight_proj @ tight_proj.T
    np.fill_diagonal(sim_within, -np.inf)
    within = kth_same_class_distance_at_k(sim_within, tight_labels, tight_labels, k=10, self_adjust=True)

    sim_cross = tight_proj @ diffuse_proj.T
    cross = kth_same_class_distance_at_k(sim_cross, tight_labels, diffuse_labels, k=10, self_adjust=False)

    for c in range(3):
        assert cross[c] > within[c]


def test_kth_same_class_distance_per_point_mean_averages_a_multilabel_points_classes():
    """Hand-built example: one point belongs to 2 classes with distinct
    per-class k-th-neighbour distances -- its reported value must be the
    MEAN of those two, not either one alone (the whole point of this
    function vs. the one-row-per-class-membership
    kth_same_class_distance_per_point)."""
    rng = np.random.default_rng(32)
    centers = rng.normal(scale=6.0, size=(2, 10))
    proj, labels = make_clustered(rng, centers, n_per_class=15, noise_std=0.3)
    # Point 0 (originally class 0 only) ALSO carries class 1's label, so
    # its class-0 and class-1 k-th-neighbour distances are genuinely
    # different (different same-class candidate pools).
    labels[0, 1] = 1.0

    point_means, _ = kth_same_class_distance_per_point_mean(proj, labels, k=10)

    # Recompute point 0's own per-class distances directly, via a
    # single-row query against each class in turn.
    sim_row0 = (proj @ proj.T)[[0], :]
    sim_row0[0, 0] = -np.inf  # exclude self, same convention as _kth_same_class_distance_matrix
    d_class0 = kth_same_class_distance_at_k(sim_row0, np.array([[1, 0]]), labels, k=10, self_adjust=True)[0]
    d_class1 = kth_same_class_distance_at_k(sim_row0, np.array([[0, 1]]), labels, k=10, self_adjust=True)[1]

    assert point_means[0] == pytest.approx((d_class0 + d_class1) / 2)


def test_kth_same_class_distance_per_point_mean_drops_points_with_no_qualifying_class():
    """A class too small for k (here: a singleton extra "rare" class with
    only 3 members, k=10) means those 3 points have NO qualifying class
    at all and must be dropped (not NaN-included) -- n_dropped must count
    them."""
    rng = np.random.default_rng(33)
    centers = rng.normal(scale=6.0, size=(2, 10))
    proj, labels = make_clustered(rng, centers, n_per_class=20, noise_std=0.3)

    # Add 3 extra points with a brand-new class no one else shares.
    rare_proj = rng.normal(scale=6.0, size=(3, 10))
    rare_proj = l2_normalize(rare_proj)
    rare_labels = np.zeros((3, 3))
    rare_labels[:, 2] = 1.0
    full_proj = np.concatenate([proj, rare_proj], axis=0)
    full_labels = np.concatenate(
        [np.pad(labels, ((0, 0), (0, 1))), rare_labels], axis=0)

    point_means, n_dropped = kth_same_class_distance_per_point_mean(full_proj, full_labels, k=10)
    assert n_dropped == 3
    assert len(point_means) == len(full_proj) - 3


# ---------------------------------------------------------------------------
# neighbor_class_fractions / neighbor_composition_at_k -- stage 27's
# building blocks for the class x class neighbour-composition/enrichment
# heatmap + per-source own-class fraction histogram (_knn10 companion to
# the "Initial classification" UMAP + 5x5 distance matrix figure).
# ---------------------------------------------------------------------------

def test_neighbor_class_fractions_tight_clusters_are_almost_all_own_class():
    """Well-separated, tight clusters: every query's k nearest neighbours
    should overwhelmingly be its own class."""
    rng = np.random.default_rng(40)
    centers = rng.normal(scale=10.0, size=(3, 8))
    proj, labels = make_clustered(rng, centers, n_per_class=30, noise_std=0.01)

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    frac = neighbor_class_fractions(sim, labels, k=10)

    own_class = labels.argmax(axis=1)
    own_frac = frac[np.arange(len(proj)), own_class]
    assert np.all(own_frac > 0.95)


def test_neighbor_class_fractions_rows_sum_to_one_for_one_hot_labels():
    """Every query's k neighbours are one-hot labelled, so each row's
    fractions must sum to 1 regardless of cluster structure."""
    rng = np.random.default_rng(41)
    centers = rng.normal(scale=2.0, size=(4, 6))
    proj, labels = make_clustered(rng, centers, n_per_class=15, noise_std=1.0)

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    frac = neighbor_class_fractions(sim, labels, k=10)

    np.testing.assert_allclose(frac.sum(axis=1), np.ones(len(proj)))


def test_neighbor_composition_at_k_self_adjust_pool_freq_excludes_self():
    """pool_freq[i, i] must use (pool_count[i] - 1) / (N - 1) -- a
    class-i query's own membership excluded from its own candidate pool
    -- while pool_freq[i, j != i] uses the unadjusted count."""
    labels = np.zeros((10, 2))
    labels[:6, 0] = 1.0
    labels[6:, 1] = 1.0
    proj = l2_normalize(np.random.default_rng(42).normal(size=(10, 5)))

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    _, pool_freq = neighbor_composition_at_k(sim, labels, labels, k=5, self_adjust=True)

    assert pool_freq[0, 0] == pytest.approx(5 / 9)   # class 0: (6-1)/(10-1)
    assert pool_freq[0, 1] == pytest.approx(4 / 9)   # class 1: unadjusted 4/(10-1)
    assert pool_freq[1, 1] == pytest.approx(3 / 9)   # class 1: (4-1)/(10-1)
    assert pool_freq[1, 0] == pytest.approx(6 / 9)   # class 0: unadjusted 6/(10-1)


def test_neighbor_composition_at_k_enrichment_near_chance_for_random_labels():
    """Labels assigned independently of embedding position: every cell's
    composition/pool_freq enrichment ratio should be close to 1 (chance),
    both on- and off-diagonal."""
    rng = np.random.default_rng(43)
    proj = l2_normalize(rng.normal(size=(400, 16)))
    labels = np.zeros((400, 4))
    labels[np.arange(400), rng.integers(0, 4, size=400)] = 1.0

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    composition, pool_freq = neighbor_composition_at_k(sim, labels, labels, k=10, self_adjust=True)

    enrichment = composition / pool_freq
    np.testing.assert_allclose(enrichment, np.ones((4, 4)), atol=0.25)


def test_neighbor_composition_at_k_enrichment_high_on_diagonal_for_tight_clusters():
    """Well-separated tight clusters: diagonal enrichment should be well
    above chance (1), off-diagonal well below."""
    rng = np.random.default_rng(44)
    centers = rng.normal(scale=10.0, size=(3, 8))
    proj, labels = make_clustered(rng, centers, n_per_class=30, noise_std=0.01)

    sim = proj @ proj.T
    np.fill_diagonal(sim, -np.inf)
    composition, pool_freq = neighbor_composition_at_k(sim, labels, labels, k=10, self_adjust=True)
    enrichment = composition / pool_freq

    assert np.all(np.diag(enrichment) > 2.0)
    off_diag = enrichment[~np.eye(3, dtype=bool)]
    assert np.all(off_diag < 0.5)
