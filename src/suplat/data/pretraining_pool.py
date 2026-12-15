import numpy as np


def pretraining_pool_indices(lab_train_idx, unlab_train_idx, test_idx,
                              friend_eligible=None, inductive=False, exclude_idx=None):
    """Dataset-level indices making up the LI-BYOL pretraining pool, in
    EXACTLY the order scripts/train_byol.py's _build_split_datasets_and_loaders
    stacks the matching ConcatDataset components, at both call sites:

    Plain site (no --labelled-pool-restrict-file, or every labelled image is
    friend-eligible): ConcatDataset([train_lab_ds_s, train_unlab_ds_s]),
    then ConcatDataset([that, test_unlab_ds_s]) when not inductive -- i.e.
    lab_train_idx ++ unlab_train_idx ++ test_idx.

    --labelled-pool-restrict-file site (friend_eligible has at least one
    False): ConcatDataset([train_lab_ds_for_loss, excluded_unlab_ds,
    train_unlab_ds_s, test_unlab_ds_s]) -- i.e. lab_train_idx[friend_eligible]
    ++ lab_train_idx[~friend_eligible] ++ unlab_train_idx ++ test_idx. Pass
    friend_eligible (a boolean mask over lab_train_idx) to reproduce this
    split; an all-True mask degenerates to the plain site's single block,
    exactly matching the real code's behaviour of leaving _train_combined_s
    untouched when n_excluded == 0.

    inductive=True drops the test_idx tail entirely (the only axis on
    which an inductive run's pool differs from the transductive one).

    exclude_idx (only meaningful with inductive=True -- --pool-exclude-file
    is a hard error without --inductive): dataset-level indices (e.g.
    val_idx_f1.npy, earlystop_final_idx_f1.npy) removed ENTIRELY from the
    pool above, wherever they land -- labelled-friend-eligible,
    labelled-pixels-only, or plain unlabelled -- unlike friend_eligible=False
    members, which stay in the pool as pixels-only. Order of the surviving
    elements is otherwise unchanged (equivalent to filtering the real
    ConcatDataset's underlying image arrays by the same masks before
    construction, not filtering the already-built pool after the fact --
    see scripts/train_byol.py's own exclusion masks for the identical
    per-array filtering that produces this same order directly).

    lab_train_idx may be empty (F_LABEL == 0.0: no labelled images at all,
    i.e. train_lab_ds_s is None in the caller) -- this degenerates to
    unlab_train_idx ++ test_idx, matching _train_combined_s = train_unlab_ds_s
    (+ test_unlab_ds_s) in that case.
    """
    lab_train_idx = np.asarray(lab_train_idx, dtype=np.int64)
    unlab_train_idx = np.asarray(unlab_train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    if friend_eligible is None:
        lab_blocks = (lab_train_idx,)
    else:
        friend_eligible = np.asarray(friend_eligible, dtype=bool)
        lab_blocks = (lab_train_idx[friend_eligible], lab_train_idx[~friend_eligible])

    tail = () if inductive else (test_idx,)
    pool = np.concatenate([*lab_blocks, unlab_train_idx, *tail])

    if exclude_idx is not None and len(exclude_idx) > 0:
        exclude_idx = np.asarray(exclude_idx, dtype=np.int64)
        pool = pool[~np.isin(pool, exclude_idx)]

    return pool
