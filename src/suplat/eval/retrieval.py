"""
retrieval.py — nDCG@k retrieval-quality metric for L2-normalised embeddings.

`ndcg_all_classes` is a line-for-line port of `nDCG_all_classes` from
notebooks/classification_nested.ipynb (Section 2.6, cell computing the
nDCG@10 sweep / compact figure) -- moved here so scripts/* can share the
exact same definition instead of re-deriving it. The notebook cell is
unchanged and should keep calling this function rather than its own
inline copy going forward.

`ndcg_at_k` generalises the same scoring rule to cross-pool retrieval
(query pool != reference pool, e.g. test queries against a train
reference pool), where there is no self-pair to exclude and the ideal
relevant count is NOT reduced by one. `ndcg_all_classes` is a thin
wrapper around it for the original same-pool, self-excluded case.

`make_rng` is the single shared source of subsampling RNGs for
scripts/diagnose_train_test_overfit.py and notebooks/
classification_nested.ipynb's Section 2.6 cell -- both must call it
rather than maintaining their own seeding scheme, for the same
never-silently-diverge reason the nDCG functions above are shared.

`kth_same_class_distance_at_k` generalises `kth_same_class_distance` to
cross-pool retrieval the same way `ndcg_at_k` generalises
`ndcg_all_classes` -- used by notebooks/classification_nested.ipynb's
stage-25 train_final/earlystop_final/test KNN-10 heatmap cell for its
off-diagonal (cross-split) cells, while the diagonal (same-split) cells
reuse scripts/diagnose_train_test_overfit.py's `local_distances()`
directly so they reproduce that script's own numbers exactly.
`kth_same_class_distance_per_point_mean` is that same cell's Row-3
histogram input: one value per point (mean over its own active classes),
vs. `kth_same_class_distance_per_point`'s one-row-per-(point,class).

`neighbor_class_fractions` and `neighbor_composition_at_k` (stage 27)
are the class x class neighbour-composition matrix used by
notebooks/classification_nested.ipynb's "Initial classification" UMAP
cell's _knn10 companion figure (Row 2: log2 enrichment heatmap, Row 3:
per-source own-class fraction). `neighbor_composition_at_k` is built on
top of `neighbor_class_fractions` the same way `ndcg_all_classes` is a
thin wrapper over the shared `ndcg_at_k` core -- the per-query fraction
matrix is computed once and both the aggregate composition/enrichment
(Row 2) and the per-source own-class fraction (Row 3) read off it.
"""

import numpy as np


def l2_normalize(x, eps=1e-10):
    """Row-wise L2-normalise `x` (N, D)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def ndcg_at_k(sim, query_labels, ref_labels, k=10, self_adjust=False):
    """nDCG@k for every label column, query pool against reference pool.

    sim: (Nq, Nr) similarity matrix. If the query pool and reference pool
    share items (e.g. same-pool retrieval), the caller must already have
    set self-pair similarities to -inf so a query never retrieves itself.
    query_labels: (Nq, C) multi-hot. ref_labels: (Nr, C) multi-hot.
    self_adjust: when True, each class's ideal relevant count (used for
    IDCG) is reduced by one, to account for a query's own item being
    present in, but excluded from, the ranked reference pool (same-pool
    retrieval). When False (cross-pool retrieval, query not itself a
    candidate), the ideal count uses the reference pool's class count
    unadjusted.

    Returns a list of length C: mean nDCG@k for queries in that class
    (NaN if no query belongs to the class).
    """
    order = np.argsort(-sim, axis=1)[:, :k]
    discount = 1.0 / np.log2(np.arange(2, k + 2))

    ndcg_per_class = []
    for c in range(query_labels.shape[1]):
        q_mask = query_labels[:, c].astype(bool)
        q_idx = np.where(q_mask)[0]
        if len(q_idx) == 0:
            ndcg_per_class.append(np.nan)
            continue
        n_ref_class = int(ref_labels[:, c].astype(bool).sum())
        n_rel = min(k, n_ref_class - (1 if self_adjust else 0))
        if n_rel <= 0:
            ndcg_per_class.append(0.0)
            continue
        idcg = discount[:n_rel].sum()
        ranked_rel = ref_labels[order[q_idx], c].astype(float)  # (n_q, k)
        dcg = (ranked_rel * discount).sum(axis=1)
        ndcg_per_class.append(float((dcg / idcg).mean()))
    return ndcg_per_class


def ndcg_all_classes(proj_norm, labels, k=10):
    """Compute nDCG@k for all label columns at once, same pool, self excluded.

    Builds the full N x N cosine-similarity matrix once, sorts it once,
    then iterates over classes. proj_norm must be L2-normalised row-wise.

    Identical semantics to notebooks/classification_nested.ipynb's
    `nDCG_all_classes` -- do not change the formula here without also
    reconciling that cell.
    """
    sim = proj_norm @ proj_norm.T  # (N, N)
    np.fill_diagonal(sim, -np.inf)
    return ndcg_at_k(sim, labels, labels, k=k, self_adjust=True)


def macro_ndcg(ndcg_per_class):
    """Macro-average (nanmean) a per-class nDCG list into one scalar."""
    return float(np.nanmean(np.asarray(ndcg_per_class, dtype=float)))


def make_rng(data_seed, fold, sw_index, test_id):
    """Independent RNG for one (data_seed, fold, sw_index, test_id) cell,
    seeded via `np.random.SeedSequence` so the resulting draws depend only
    on those four integers -- never on what order cells happen to be
    processed in.

    This replaces a single rng created once and advanced sequentially
    across an entire fold x sw x test loop (the bug traced in
    claude/handover-nested-cv.md stage 23: only the very first cell
    processed in that loop got a "fresh" rng state; every other cell's
    draws silently depended on how many draws every earlier cell in the
    loop had already consumed, so e.g. re-running with a different
    --folds/--sw-values subset, or in a different order, silently changed
    every other cell's numbers too).

    `sw_index` must be the index into a FIXED, canonical sw-value list
    (e.g. scripts/diagnose_train_test_overfit.py's module-level
    SW_VALUES) -- NOT whatever subset/order a particular run's
    --sw-values happens to use, so a given sw value always gets the same
    seed regardless of which other sw values were run alongside it.
    `test_id` identifies which of the (up to 4) subsampling procedures
    within that cell is being seeded (1-4, matching
    diagnose_train_test_overfit.py's test numbering; cross_retrieval,
    "test 2", draws nothing and never calls this). Callers that draw more
    than once within the same test (e.g. test 1's 20 pool-size-control
    draws) pass the SAME returned rng to every draw in that test,
    consuming it sequentially WITHIN the cell -- that's fine and still
    fully deterministic; only cross-cell order-independence is the
    guarantee this function makes.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(data_seed), int(fold), int(sw_index), int(test_id)])
    )


def _kth_same_class_distance_matrix(proj_norm):
    """Shared setup for kth_same_class_distance / kth_same_class_distance_per_point
    -- the full pairwise cosine-distance matrix and self-excluded
    similarity ranking, computed once so both can reuse it rather than
    each re-doing the same O(N^2) work."""
    sim = proj_norm @ proj_norm.T  # (N, N)
    np.fill_diagonal(sim, -np.inf)
    dist = 1.0 - sim
    order = np.argsort(-sim, axis=1)  # (N, N), descending similarity == ascending distance
    return dist, order


def kth_same_class_distance(proj_norm, labels, k=10):
    """Per-class mean cosine distance to each point's k-th nearest
    same-class neighbour, within the same pool (self excluded).

    proj_norm must be L2-normalised row-wise. For each label column c,
    averages over points carrying that label the distance (1 - cosine
    similarity) to their k-th nearest same-class neighbour; points with
    fewer than k same-class neighbours elsewhere in the pool are excluded
    from that class's average. Returns a list of length C (NaN if no
    point in the class has >= k same-class neighbours), mirroring
    `ndcg_all_classes`'s per-class return convention.
    """
    dist, order = _kth_same_class_distance_matrix(proj_norm)

    dist_per_class = []
    for c in range(labels.shape[1]):
        mask = labels[:, c].astype(bool)
        class_idx = np.where(mask)[0]
        # Every point in class_idx is itself part of `mask`, but self is
        # pushed to the last rank (sim=-inf) and is never a valid same-
        # class NEIGHBOUR -- so only (class size - 1) real candidates are
        # ever available. Without the "-1" here, a class exactly of size
        # k would wrongly accept self as the k-th neighbour (dist=inf).
        if len(class_idx) - 1 < k:
            dist_per_class.append(np.nan)
            continue
        same_mask_ranked = mask[order[class_idx]]          # (n_class, N)
        cumcount = np.cumsum(same_mask_ranked, axis=1)
        pos = np.argmax(cumcount >= k, axis=1)              # (n_class,)
        dist_ranked = dist[class_idx[:, None], order[class_idx]]  # (n_class, N)
        kth_dist = dist_ranked[np.arange(len(class_idx)), pos]
        dist_per_class.append(float(kth_dist.mean()))
    return dist_per_class


def kth_same_class_distance_at_k(sim, query_labels, pool_labels, k=10, self_adjust=False):
    """Per-class mean cosine distance from query points to their k-th
    nearest same-class neighbour in a (possibly different) POOL.

    Generalises `kth_same_class_distance` to cross-pool retrieval (query
    pool != candidate pool) -- mirrors `ndcg_at_k`'s relationship to
    `ndcg_all_classes` exactly, including its `self_adjust` contract:
    if the query pool and the candidate pool are actually the SAME set
    (same-pool, self excluded), the caller must already have set
    self-pair similarities in `sim` to -inf and pass `self_adjust=True`
    (reducing the pool's own-class member count by one, since a query's
    own item sits in, but is excluded from, its class's candidate pool --
    same reasoning as `kth_same_class_distance`'s "class size - 1"
    check). `self_adjust=False` (genuine cross-pool, no self-pair exists)
    uses the pool's class count unadjusted, same as `ndcg_at_k`.

    sim: (Nq, Np) cosine-similarity matrix. query_labels: (Nq, C).
    pool_labels: (Np, C). Returns a list of length C (NaN if no query
    point belongs to the class, or the pool's class has fewer than k
    eligible candidates).

    `kth_same_class_distance(proj_norm, labels, k)` is exactly
    `kth_same_class_distance_at_k(sim, labels, labels, k, self_adjust=True)`
    with `sim = proj_norm @ proj_norm.T`, diagonal set to -inf --
    verified by test, not just by inspection (see
    tests/test_diagnose_train_test_overfit.py).
    """
    dist = 1.0 - sim
    order = np.argsort(-sim, axis=1)

    dist_per_class = []
    for c in range(query_labels.shape[1]):
        q_mask = query_labels[:, c].astype(bool)
        q_idx = np.where(q_mask)[0]
        if len(q_idx) == 0:
            dist_per_class.append(np.nan)
            continue
        n_pool_class = int(pool_labels[:, c].astype(bool).sum()) - (1 if self_adjust else 0)
        if n_pool_class < k:
            dist_per_class.append(np.nan)
            continue
        pool_mask = pool_labels[:, c].astype(bool)
        same_mask_ranked = pool_mask[order[q_idx]]          # (n_q, Np)
        cumcount = np.cumsum(same_mask_ranked, axis=1)
        pos = np.argmax(cumcount >= k, axis=1)               # (n_q,)
        dist_ranked = dist[q_idx[:, None], order[q_idx]]     # (n_q, Np)
        kth_dist = dist_ranked[np.arange(len(q_idx)), pos]
        dist_per_class.append(float(kth_dist.mean()))
    return dist_per_class


def kth_same_class_distance_per_point_mean(proj_norm, labels, k=10):
    """Per-point mean distance to the k-th nearest same-class neighbour,
    averaged ACROSS the point's own active classes.

    Unlike `kth_same_class_distance_per_point` (one row per (point,
    class-membership) pair -- a multi-label point is implicitly counted
    once per label it carries), this gives exactly ONE value per point:
    the mean of its per-class k-th-neighbour distances over only the
    classes that have >= k same-class neighbours available (same
    inclusion rule as `kth_same_class_distance`). A point with NO
    qualifying class is dropped entirely (there is nothing meaningful to
    average).

    proj_norm must be L2-normalised row-wise, same pool, self excluded.
    Returns (point_distances, n_dropped): `point_distances` is a (M,)
    array (M <= N, the points with >= 1 qualifying class), `n_dropped`
    is N - M.
    """
    dist, order = _kth_same_class_distance_matrix(proj_norm)
    n_points = proj_norm.shape[0]
    sums = np.zeros(n_points)
    counts = np.zeros(n_points, dtype=int)

    for c in range(labels.shape[1]):
        mask = labels[:, c].astype(bool)
        class_idx = np.where(mask)[0]
        if len(class_idx) - 1 < k:
            continue
        same_mask_ranked = mask[order[class_idx]]
        cumcount = np.cumsum(same_mask_ranked, axis=1)
        pos = np.argmax(cumcount >= k, axis=1)
        dist_ranked = dist[class_idx[:, None], order[class_idx]]
        kth_dist = dist_ranked[np.arange(len(class_idx)), pos]
        sums[class_idx] += kth_dist
        counts[class_idx] += 1

    has_class = counts > 0
    point_distances = sums[has_class] / counts[has_class]
    n_dropped = int(n_points - has_class.sum())
    return point_distances, n_dropped


def kth_same_class_distance_per_point(proj_norm, labels, k=10):
    """Per-point counterpart of `kth_same_class_distance`: instead of one
    mean-per-class scalar, returns every individual point's own distance
    to its k-th nearest same-class neighbour.

    Returns a list of (class_idx, distance) pairs -- one pair per point
    that has >= k same-class neighbours available (points/classes without
    enough are omitted entirely, the same cases `kth_same_class_distance`
    reports as NaN at the class-mean level; a point that belongs to
    several classes, i.e. multi-hot `labels`, contributes one independent
    pair per class it belongs to, since its same-class pool differs per
    class). Used by scripts/diagnose_train_test_overfit.py to save the
    raw per-point distances behind its aggregated test 4 statistic, e.g.
    for a 10th-neighbour histogram.
    """
    dist, order = _kth_same_class_distance_matrix(proj_norm)

    records = []
    for c in range(labels.shape[1]):
        mask = labels[:, c].astype(bool)
        class_idx = np.where(mask)[0]
        if len(class_idx) - 1 < k:
            continue
        same_mask_ranked = mask[order[class_idx]]
        cumcount = np.cumsum(same_mask_ranked, axis=1)
        pos = np.argmax(cumcount >= k, axis=1)
        dist_ranked = dist[class_idx[:, None], order[class_idx]]
        kth_dist = dist_ranked[np.arange(len(class_idx)), pos]
        records.extend((c, float(d)) for d in kth_dist)
    return records


def neighbor_class_fractions(sim, pool_labels, k=10):
    """Per-query fraction of each query's k nearest pool neighbours that
    carry each pool class.

    sim: (Nq, Np) similarity matrix. If the query pool and candidate pool
    are the same set (same-pool retrieval), the caller must already have
    set self-pair similarities to -inf, same convention as every other
    function in this module -- a query never retrieves itself.
    pool_labels: (Np, C) one-hot/multi-hot; a multi-label neighbour
    contributes to every class fraction it carries (no normalisation
    across classes -- a neighbour counted in two classes contributes to
    both column sums).

    Returns (Nq, C): row q, column j = fraction of query q's k nearest
    neighbours carrying pool label j.
    """
    order = np.argsort(-sim, axis=1)[:, :k]  # (Nq, k) pool indices
    return pool_labels[order].mean(axis=1)


def neighbor_composition_at_k(sim, query_labels, pool_labels, k=10, self_adjust=False):
    """Class x class neighbour-composition / chance-enrichment matrix,
    built on `neighbor_class_fractions`.

    composition[i, j]: mean, over queries carrying class i, of the
    fraction of their k nearest pool neighbours carrying class j.
    pool_freq[i, j]: class j's frequency within class-i queries'
    candidate pool -- divide composition by pool_freq to get a
    chance-normalised enrichment ratio (1 = chance, as if neighbours were
    drawn at random from the pool).

    self_adjust=True: query pool and candidate pool are the SAME set, and
    `sim` must already have self-pairs set to -inf (same convention as
    every other self_adjust use in this module). A class-i query's own
    membership is then excluded from its own candidate pool, so
    pool_freq[i, i] uses (pool_count[i] - 1) / (Np - 1) while
    pool_freq[i, j != i] uses the unadjusted pool_count[j] / (Np - 1).
    self_adjust=False (genuine cross-pool, no self-pair exists) uses
    pool_count[j] / Np for every row.

    query_labels/pool_labels: (N, C) one-hot (multi-label queries
    contribute to every row/column they carry, same convention as
    `neighbor_class_fractions`). Returns (composition, pool_freq), each
    (C, C) (NaN row i if no query carries class i).
    """
    frac = neighbor_class_fractions(sim, pool_labels, k=k)  # (Nq, C)
    n_classes = query_labels.shape[1]
    n_pool = pool_labels.shape[0]
    pool_count = pool_labels.sum(axis=0).astype(float)
    denom = n_pool - (1 if self_adjust else 0)

    composition = np.full((n_classes, n_classes), np.nan)
    pool_freq = np.full((n_classes, n_classes), np.nan)
    for i in range(n_classes):
        q_idx = np.where(query_labels[:, i].astype(bool))[0]
        if len(q_idx) == 0:
            continue
        composition[i] = frac[q_idx].mean(axis=0)
        row_count = pool_count.copy()
        if self_adjust:
            row_count[i] -= 1
        pool_freq[i] = row_count / denom
    return composition, pool_freq
