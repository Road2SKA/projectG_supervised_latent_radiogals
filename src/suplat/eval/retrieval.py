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
    sim = proj_norm @ proj_norm.T  # (N, N)
    np.fill_diagonal(sim, -np.inf)
    dist = 1.0 - sim
    order = np.argsort(-sim, axis=1)  # (N, N), descending similarity == ascending distance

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
