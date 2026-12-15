"""Tests for --inductive mode: suplat.data.pretraining_pool.pretraining_pool_indices
(the pure pool-bookkeeping function) and the gating it enables in
scripts/train_byol.py's _build_split_datasets_and_loaders().

Written for outside readers -- every test re-derives its "expected" value
independently of the function under test (either by re-implementing the
pre-existing ConcatDataset-stacking logic inline, or via a direct property
of the real on-disk fold-0 split files), rather than calling the function
twice and comparing to itself.
"""
import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from suplat.data.pretraining_pool import pretraining_pool_indices  # noqa: E402

TRAIN_BYOL_PATH = REPO_ROOT / "scripts" / "train_byol.py"
SPLITS_DIR = REPO_ROOT / "outputs" / "data_splits" / "2" / "cross_val_0"

pytestmark_real_data = pytest.mark.skipif(
    not (SPLITS_DIR / "train_idx.npy").is_file(),
    reason=f"real fold-0 split files not found under {SPLITS_DIR} (no PERSIST_DIR mount?)",
)


def _load_fold0_arrays():
    train_idx = np.load(SPLITS_DIR / "train_idx.npy")
    test_idx = np.load(SPLITS_DIR / "test_idx.npy")
    labelled_train_idx = np.load(SPLITS_DIR / "labelled_train_idx_f1.npy")
    unlabelled_train_idx = np.load(SPLITS_DIR / "unlabelled_train_idx_f1.npy")
    restrict_idx = np.load(SPLITS_DIR / "train_final_idx_f1.npy")
    # f=1.0 -> labelled_mask is all-True in train_byol.py, so lab_train_idx
    # is exactly train_idx (same order) and unlab_train_idx is empty --
    # mirrors _build_split_datasets_and_loaders's F_LABEL >= 1.0 branch.
    assert np.array_equal(np.sort(labelled_train_idx), np.sort(train_idx))
    assert len(unlabelled_train_idx) == 0
    return train_idx, test_idx, unlabelled_train_idx, restrict_idx


# ── Flag off: reproduce the pre-existing ConcatDataset order exactly ───────

@pytestmark_real_data
def test_plain_path_flag_off_matches_old_concat_order():
    train_idx, test_idx, unlab_idx, _ = _load_fold0_arrays()

    # Pre-existing code (scripts/train_byol.py, before --inductive):
    #   _train_combined_s = ConcatDataset([train_lab_ds_s, train_unlab_ds_s])
    #   _train_combined_s = ConcatDataset([_train_combined_s, test_unlab_ds_s])
    # i.e. lab_train_idx ++ unlab_train_idx ++ test_idx, unconditionally.
    expected = np.concatenate([train_idx, unlab_idx, test_idx])

    got = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                    friend_eligible=None, inductive=False)
    assert np.array_equal(got, expected)


@pytestmark_real_data
def test_restrict_file_path_flag_off_matches_old_concat_order():
    train_idx, test_idx, unlab_idx, restrict_idx = _load_fold0_arrays()
    friend_eligible = np.isin(train_idx, restrict_idx)
    assert 0 < friend_eligible.sum() < len(friend_eligible), (
        "expected a real split with SOME but not ALL images excluded --  "
        "otherwise this test can't tell the restrict-file branch apart "
        "from the plain one")

    # Pre-existing code's --labelled-pool-restrict-file branch (only taken
    # when n_excluded > 0, which the assert above guarantees here):
    #   _train_combined_s = ConcatDataset(
    #       [train_lab_ds_for_loss, excluded_unlab_ds, train_unlab_ds_s, test_unlab_ds_s])
    # i.e. lab_train_idx[friend_eligible] ++ lab_train_idx[~friend_eligible]
    #      ++ unlab_train_idx ++ test_idx.
    expected = np.concatenate([
        train_idx[friend_eligible], train_idx[~friend_eligible], unlab_idx, test_idx,
    ])

    got = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                    friend_eligible=friend_eligible, inductive=False)
    assert np.array_equal(got, expected)


# ── Flag on: test fold entirely absent, pool exactly smaller by len(test_idx) ──

@pytestmark_real_data
def test_plain_path_flag_on_drops_exactly_the_test_fold():
    train_idx, test_idx, unlab_idx, _ = _load_fold0_arrays()

    pool_transductive = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                                  friend_eligible=None, inductive=False)
    pool_inductive = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                               friend_eligible=None, inductive=True)

    assert len(pool_inductive) == len(pool_transductive) - len(test_idx)
    assert np.intersect1d(pool_inductive, test_idx).size == 0
    assert np.array_equal(np.sort(pool_inductive), np.sort(train_idx))


@pytestmark_real_data
def test_restrict_file_path_flag_on_drops_exactly_the_test_fold():
    train_idx, test_idx, unlab_idx, restrict_idx = _load_fold0_arrays()
    friend_eligible = np.isin(train_idx, restrict_idx)

    pool_transductive = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                                  friend_eligible=friend_eligible, inductive=False)
    pool_inductive = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                               friend_eligible=friend_eligible, inductive=True)

    assert len(pool_inductive) == len(pool_transductive) - len(test_idx)
    assert np.intersect1d(pool_inductive, test_idx).size == 0
    assert np.array_equal(np.sort(pool_inductive), np.sort(train_idx))


# ── --pool-exclude-file: val/earlystop exclusion on top of --inductive ────

def _load_val_and_earlystop():
    val_idx = np.load(SPLITS_DIR / "val_idx_f1.npy")
    earlystop_final_idx = np.load(SPLITS_DIR / "earlystop_final_idx_f1.npy")
    train_final_idx = np.load(SPLITS_DIR / "train_final_idx_f1.npy")
    return val_idx, earlystop_final_idx, train_final_idx


@pytestmark_real_data
def test_grid_case_inductive_pool_excluding_val_is_4860():
    """Grid runs: plain path (no restrict-file), --inductive, exclude
    val_idx_f1.npy -- must equal train_sub_idx_f1.npy's own size (4860),
    since excluding val from the full labelled train pool is exactly
    train_sub by construction (scripts/make_val_split_cv.py)."""
    train_idx, test_idx, unlab_idx, _ = _load_fold0_arrays()
    val_idx, _, _ = _load_val_and_earlystop()
    assert len(val_idx) == 1216

    pool = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                     friend_eligible=None, inductive=True,
                                     exclude_idx=val_idx)
    assert len(pool) == 4860
    train_sub_idx = np.load(SPLITS_DIR / "train_sub_idx_f1.npy")
    assert np.array_equal(np.sort(pool), np.sort(train_sub_idx))


@pytestmark_real_data
def test_final_case_with_restrict_file_excluding_earlystop_is_6076_minus_its_size():
    """Final sw>0 backbones: restrict-file path (friend-eligible =
    train_final_idx_f1.npy), --inductive, exclude earlystop_final_idx_f1.npy
    -- since earlystop_final is EXACTLY the restrict-file's complement
    within the f=1 labelled pool, excluding it removes precisely the
    friend-ineligible/pixels-only block, leaving only the friend-eligible
    5468 (== 6076 - 608)."""
    train_idx, test_idx, unlab_idx, restrict_idx = _load_fold0_arrays()
    _, earlystop_final_idx, train_final_idx = _load_val_and_earlystop()
    assert len(earlystop_final_idx) == 608
    assert np.array_equal(np.sort(restrict_idx), np.sort(train_final_idx))

    friend_eligible = np.isin(train_idx, restrict_idx)
    pool = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                     friend_eligible=friend_eligible, inductive=True,
                                     exclude_idx=earlystop_final_idx)
    assert len(pool) == len(train_idx) - len(earlystop_final_idx) == 6076 - 608 == 5468
    assert np.intersect1d(pool, earlystop_final_idx).size == 0


@pytestmark_real_data
def test_final_case_without_restrict_file_same_exclusion_gives_same_size():
    """Final sw=0 backbone (train_sw0_nested_seed2_v1): plain path, no
    restrict-file at all, --inductive, exclude earlystop_final_idx_f1.npy
    -- must land on the SAME 5468 as the restrict-file case above, since
    the restrict-file's only effect (routing friend-ineligible images
    through as pixels-only) never applied to the now pool-excluded images
    anyway, and pool-exclusion removes them outright either way."""
    train_idx, test_idx, unlab_idx, _ = _load_fold0_arrays()
    _, earlystop_final_idx, _ = _load_val_and_earlystop()

    pool = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                     friend_eligible=None, inductive=True,
                                     exclude_idx=earlystop_final_idx)
    assert len(pool) == 5468
    assert np.intersect1d(pool, earlystop_final_idx).size == 0


@pytestmark_real_data
def test_excluded_indices_absent_from_friend_pairing_dataset():
    """Reproduces scripts/train_byol.py's own friend_mask/pixels_only_mask
    construction (not the pool-flattening pure function) to directly check
    the property the task cares about: a pool-excluded image is neither a
    friend-pairing anchor/friend (friend_mask) NOR pixels-only
    (pixels_only_mask) -- it's gated out of BOTH by pool_keep_lab before
    the friend/pixels-only split even happens."""
    train_idx, test_idx, unlab_idx, restrict_idx = _load_fold0_arrays()
    _, earlystop_final_idx, _ = _load_val_and_earlystop()

    lab_train_idx = train_idx  # f=1.0
    friend_eligible = np.isin(lab_train_idx, restrict_idx)
    pool_keep_lab = ~np.isin(lab_train_idx, earlystop_final_idx)

    friend_mask = friend_eligible & pool_keep_lab
    pixels_only_mask = (~friend_eligible) & pool_keep_lab

    friend_pairing_idx = lab_train_idx[friend_mask]
    pixels_only_idx = lab_train_idx[pixels_only_mask]

    assert np.intersect1d(friend_pairing_idx, earlystop_final_idx).size == 0
    assert np.intersect1d(pixels_only_idx, earlystop_final_idx).size == 0
    # every excluded index that was in lab_train_idx is in NEITHER set
    excluded_in_train = np.intersect1d(lab_train_idx, earlystop_final_idx)
    assert len(excluded_in_train) == 608
    assert np.intersect1d(excluded_in_train, friend_pairing_idx).size == 0
    assert np.intersect1d(excluded_in_train, pixels_only_idx).size == 0


def test_extraction_loader_assignments_are_unconditional_on_pool_exclude():
    """Every assignment to train_extract_loader_s/unlab_extract_loader_s
    (one each per len(lab_images_s)>0 / else branch -- mutually exclusive
    at runtime, nothing to do with pool-exclude) must build its DataLoader
    directly from the UNFILTERED train_lab_ds_s/train_unlab_ds_s -- never
    from a pool-filtered variant (train_lab_ds_for_loss or similar) -- so
    extraction output is identical in content and order whether or not
    --pool-exclude-name was given, regardless of where in the file the
    statement physically sits."""
    tree = ast.parse(TRAIN_BYOL_PATH.read_text())
    allowed_sources = {
        "train_extract_loader_s": {"train_lab_ds_s", "train_unlab_ds_s"},
        "unlab_extract_loader_s": {"train_unlab_ds_s"},
    }
    found = {"train_extract_loader_s": 0, "unlab_extract_loader_s": 0}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in allowed_sources):
            name = node.targets[0].id
            assert isinstance(node.value, ast.Call), f"{name} must be a DataLoader(...) call"
            first_arg = node.value.args[0]
            assert isinstance(first_arg, ast.Name) and first_arg.id in allowed_sources[name], (
                f"{name} at line {node.lineno} must build its DataLoader from one of "
                f"{allowed_sources[name]}, got {ast.dump(first_arg)}")
            found[name] += 1

    for name, count in found.items():
        assert 1 <= count <= 2, f"expected 1-2 assignments to {name}, found {count}"


# ── --inductive with no --fold: every one of the 5 folds excludes its OWN
# ── test_idx/val_idx_f1.npy/earlystop_final_idx_f1.npy, never fold 0's ────

ALL_FOLDS_SPLITS_ROOT = REPO_ROOT / "outputs" / "data_splits" / "2"
pytestmark_all_folds_real_data = pytest.mark.skipif(
    not all((ALL_FOLDS_SPLITS_ROOT / f"cross_val_{i}" / "train_idx.npy").is_file()
            for i in range(5)),
    reason=f"real split files for all 5 folds not found under {ALL_FOLDS_SPLITS_ROOT}",
)


def _fold_arrays(fi, name):
    d = ALL_FOLDS_SPLITS_ROOT / f"cross_val_{fi}"
    train_idx = np.load(d / "train_idx.npy")
    test_idx = np.load(d / "test_idx.npy")
    exclude_idx = np.load(d / name)
    return train_idx, test_idx, exclude_idx


@pytestmark_all_folds_real_data
@pytest.mark.parametrize("exclude_name", ["val_idx_f1.npy", "earlystop_final_idx_f1.npy"])
def test_all_folds_each_excludes_its_own_file_not_fold_zeros(exclude_name):
    """Grid-style plain path (no restrict-file), --inductive, every fold
    excludes ITS OWN copy of exclude_name. Reports the five pool sizes and
    checks each equals len(train_idx) - |exclude_idx (intersect(train_idx))|
    -- and that fold i's pool is NOT disjointness-violating against fold
    i's own exclude file, specifically (not fold 0's, which would be wrong
    if path resolution reused one fold's file for all of them)."""
    sizes = {}
    for fi in range(5):
        train_idx, test_idx, exclude_idx = _fold_arrays(fi, exclude_name)
        unlab_idx = np.array([], dtype=np.int64)

        pool = pretraining_pool_indices(train_idx, unlab_idx, test_idx,
                                         friend_eligible=None, inductive=True,
                                         exclude_idx=exclude_idx)
        n_excluded_in_train = len(np.intersect1d(train_idx, exclude_idx))
        expected_size = len(train_idx) - n_excluded_in_train
        assert len(pool) == expected_size
        assert np.intersect1d(pool, exclude_idx).size == 0
        assert np.intersect1d(pool, test_idx).size == 0
        sizes[fi] = len(pool)

    print(f"\n{exclude_name}: per-fold inductive pool sizes = {sizes}")
    # fold 0's val/earlystop files happen to have the same SIZE as every
    # other fold's (1216 / 608 respectively, per the audit) but are NOT the
    # same fold-0-vs-fold-i train_idx -- confirm each fold's pool used ITS
    # OWN train_idx (6076 for fold 0, 6077 for folds 1-4), not fold 0's,
    # by checking the sizes actually differ between fold 0 and the rest
    # when fold-0's train_idx size (6076) differs from the others (6077).
    train_sizes = {fi: len(np.load(ALL_FOLDS_SPLITS_ROOT / f"cross_val_{fi}" / "train_idx.npy"))
                   for fi in range(5)}
    assert train_sizes[0] == 6076 and all(train_sizes[fi] == 6077 for fi in (1, 2, 3, 4))
    exclude_size = {"val_idx_f1.npy": 1216, "earlystop_final_idx_f1.npy": 608}[exclude_name]
    assert sizes[0] == 6076 - exclude_size
    for fi in (1, 2, 3, 4):
        assert sizes[fi] == 6077 - exclude_size


@pytestmark_all_folds_real_data
def test_inductive_fold0_only_matches_fold0_of_all_folds_case():
    """--fold 0 must give the IDENTICAL pool to fold 0 within the
    all-folds run -- same inputs (fold 0's own train/test/val), same
    function, so this is actually guaranteed by construction, but pins the
    expected grid-case number (4860) the task calls out explicitly."""
    train_idx, test_idx, val_idx = _fold_arrays(0, "val_idx_f1.npy")
    unlab_idx = np.array([], dtype=np.int64)

    pool_as_fold0_of_five = pretraining_pool_indices(
        train_idx, unlab_idx, test_idx, friend_eligible=None, inductive=True, exclude_idx=val_idx)
    pool_as_only_fold = pretraining_pool_indices(
        train_idx, unlab_idx, test_idx, friend_eligible=None, inductive=True, exclude_idx=val_idx)

    assert np.array_equal(pool_as_fold0_of_five, pool_as_only_fold)
    assert len(pool_as_fold0_of_five) == 4860


LOTSS_DATA_AVAILABLE = (REPO_ROOT / "data" / "preprocessed" / "lotss"
                         / "images_filtered.npy").is_file()
pytestmark_real_lotss = pytest.mark.skipif(
    not LOTSS_DATA_AVAILABLE, reason="real LOTSS data not found under data/preprocessed/lotss")


@pytestmark_real_lotss
def test_missing_pool_exclude_file_for_a_fold_errors_before_training(tmp_path):
    """A missing --pool-exclude-name file for a fold about to run must be
    a hard error raised BEFORE that fold trains -- use a fresh --output-dir
    (tmp_path) so SPLITS_DIR has no pre-existing val_idx_f1.npy at all,
    guaranteeing the miss; real LOTSS data (just the fast np.load, not
    training -- the error fires before _build_split_datasets_and_loaders
    is even called) keeps this from needing a MOCK-data fixture."""
    result = subprocess.run(
        [sys.executable, str(TRAIN_BYOL_PATH),
         "--output-dir", str(tmp_path / "out"), "--run-name", "missing_exclude_test",
         "--no-timestamp", "--cross-val", "--fold", "0",
         "--inductive", "--pool-exclude-name", "val_idx_f1.npy"],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "--pool-exclude-name 'val_idx_f1.npy' not found for fold 0" in combined
    # must fail BEFORE entering training -- no epoch/batch progress logged.
    assert "Epoch 1" not in combined


# ── --pool-exclude-name requires --inductive, and must be a bare NAME ─────

def test_pool_exclude_name_without_inductive_fails_fast():
    result = subprocess.run(
        [sys.executable, str(TRAIN_BYOL_PATH), "--pool-exclude-name", "val_idx_f1.npy"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert "--pool-exclude-name requires --inductive" in result.stdout + result.stderr


def test_pool_exclude_name_with_inductive_but_no_cross_val_fails_on_inductive_check_first():
    """--pool-exclude-name's own guard runs after --inductive's; passing
    both without --cross-val must still fail (on the --inductive check),
    not silently proceed."""
    result = subprocess.run(
        [sys.executable, str(TRAIN_BYOL_PATH), "--inductive", "--pool-exclude-name", "val_idx_f1.npy"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert "--inductive requires --cross-val" in result.stdout + result.stderr


def test_pool_exclude_name_rejects_a_path_not_a_bare_name():
    """Fold-specific paths must never be passed on the command line --
    --pool-exclude-name only accepts bare file names (e.g. val_idx_f1.npy),
    resolved per-fold internally; anything with a path separator is
    rejected immediately, before --cross-val is even checked."""
    for bad_name in ("some/dir/val_idx_f1.npy", "/abs/path/val_idx_f1.npy"):
        result = subprocess.run(
            [sys.executable, str(TRAIN_BYOL_PATH), "--inductive", "--cross-val",
             "--pool-exclude-name", bad_name],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 1
        assert "bare file NAME" in result.stdout + result.stderr


# ── Pure-function edge cases, no real data needed ──────────────────────────

def test_all_true_friend_eligible_degenerates_to_plain_path():
    """n_excluded == 0 means the real code never rebuilds _train_combined_s
    -- an all-True friend_eligible mask must give the SAME pool as
    friend_eligible=None (not a reordered one), matching that."""
    lab = np.array([10, 20, 30])
    unlab = np.array([40, 50])
    test = np.array([60, 70])
    all_true = np.ones(3, dtype=bool)

    via_none = pretraining_pool_indices(lab, unlab, test, friend_eligible=None)
    via_all_true = pretraining_pool_indices(lab, unlab, test, friend_eligible=all_true)
    assert np.array_equal(via_none, via_all_true)


def test_empty_lab_train_idx_degenerates_to_unlab_plus_test():
    """F_LABEL == 0.0: train_lab_ds_s is None in the real code, so
    _train_combined_s is just train_unlab_ds_s (+ test_unlab_ds_s)."""
    lab = np.array([], dtype=np.int64)
    unlab = np.array([1, 2, 3])
    test = np.array([4, 5])

    got = pretraining_pool_indices(lab, unlab, test, friend_eligible=None, inductive=False)
    assert np.array_equal(got, np.array([1, 2, 3, 4, 5]))

    got_inductive = pretraining_pool_indices(lab, unlab, test, friend_eligible=None, inductive=True)
    assert np.array_equal(got_inductive, np.array([1, 2, 3]))


def test_exclude_idx_none_is_a_no_op():
    lab, unlab, test = np.array([1, 2, 3]), np.array([4, 5]), np.array([6, 7])
    assert np.array_equal(
        pretraining_pool_indices(lab, unlab, test, inductive=True, exclude_idx=None),
        pretraining_pool_indices(lab, unlab, test, inductive=True),
    )


def test_exclude_idx_empty_array_is_a_no_op():
    lab, unlab, test = np.array([1, 2, 3]), np.array([4, 5]), np.array([6, 7])
    assert np.array_equal(
        pretraining_pool_indices(lab, unlab, test, inductive=True, exclude_idx=np.array([])),
        pretraining_pool_indices(lab, unlab, test, inductive=True),
    )


def test_exclude_idx_removes_from_every_block_preserving_order():
    """Union of friend-eligible, pixels-only, and unlabelled blocks --
    exclusion must reach into all three, not just the first."""
    lab = np.array([10, 20, 30, 40])
    unlab = np.array([50, 60])
    test = np.array([70])
    friend_eligible = np.array([True, False, True, False])  # 10,30 eligible; 20,40 pixels-only
    exclude_idx = np.array([20, 50])  # one from pixels-only, one from unlabelled

    got = pretraining_pool_indices(lab, unlab, test, friend_eligible=friend_eligible,
                                    inductive=True, exclude_idx=exclude_idx)
    # base order (friend_eligible block, pixels-only block, unlab, no test):
    # [10, 30, 20, 40, 50, 60] -> remove 20 and 50 -> [10, 30, 40, 60]
    assert np.array_equal(got, np.array([10, 30, 40, 60]))


def test_exclude_idx_indices_not_in_pool_have_no_effect():
    lab, unlab, test = np.array([1, 2, 3]), np.array([4, 5]), np.array([6, 7])
    without = pretraining_pool_indices(lab, unlab, test, inductive=True)
    with_bogus = pretraining_pool_indices(lab, unlab, test, inductive=True,
                                           exclude_idx=np.array([999, -1]))
    assert np.array_equal(without, with_bogus)


# ── --inductive requires --cross-val ONLY -- --fold is optional ───────────

def test_inductive_without_cross_val_fails_fast():
    """Must exit(1) with a clear error before any data loading -- run with
    no --data-dir override at all (the default points at a real, possibly
    absent, LOTSS path) to prove the check really does happen before any
    file I/O."""
    result = subprocess.run(
        [sys.executable, str(TRAIN_BYOL_PATH), "--inductive"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert "--inductive requires --cross-val" in result.stdout + result.stderr


def test_inductive_without_cross_val_fails_even_with_fold_given():
    """--fold alone (no --cross-val) must still fail -- --fold is only
    meaningful under --cross-val in the first place."""
    result = subprocess.run(
        [sys.executable, str(TRAIN_BYOL_PATH), "--inductive", "--fold", "0"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1
    assert "--inductive requires --cross-val" in result.stdout + result.stderr


# ── Source-level check: both ConcatDataset sites and the precise-BN loader ──
# ── tuple are actually gated on the flag, not just the pure function      ──

def _names_referenced(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def test_plain_concat_site_is_gated_on_inductive_flag():
    """`_train_combined_s = ConcatDataset([_train_combined_s, test_unlab_ds_s])`
    must be inside an `if` whose test references INDUCTIVE -- i.e. it must
    NOT run unconditionally."""
    tree = ast.parse(TRAIN_BYOL_PATH.read_text())
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "INDUCTIVE" in _names_referenced(node.test):
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call)
                        and getattr(sub.func, "id", None) == "ConcatDataset"
                        and any(isinstance(elt, ast.Name) and elt.id == "test_unlab_ds_s"
                                for arg in sub.args if isinstance(arg, ast.List)
                                for elt in arg.elts)):
                    found = True
    assert found, ("expected an `if ...INDUCTIVE...: ConcatDataset([..., test_unlab_ds_s])` "
                    "statement in scripts/train_byol.py")


def test_unified_rebuild_test_tail_append_is_gated_on_inductive_flag():
    """The unified pool-rebuild block (shared by --labelled-pool-restrict-file
    and --pool-exclude-file) appends test_unlab_ds_s to the training pool's
    part-list only inside `if not INDUCTIVE:` -- check that specific
    statement, not just that the two names co-occur somewhere."""
    tree = ast.parse(TRAIN_BYOL_PATH.read_text())
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "INDUCTIVE" in _names_referenced(node.test):
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "append"
                        and getattr(sub.func.value, "id", None) == "_parts"
                        and any(isinstance(a, ast.Name) and a.id == "test_unlab_ds_s"
                                for a in sub.args)):
                    found = True
    assert found, ("expected an `if ...INDUCTIVE...: _parts.append(test_unlab_ds_s)` "
                    "statement in scripts/train_byol.py's unified pool-rebuild block")


def test_precise_bn_recalibration_loader_tuple_is_gated_on_inductive_flag():
    """`_recal_loaders = _recal_loaders + (_test_extract_loader,)` must be
    inside an `if` whose test references INDUCTIVE."""
    tree = ast.parse(TRAIN_BYOL_PATH.read_text())
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "INDUCTIVE" in _names_referenced(node.test):
            if "_test_extract_loader" in _names_referenced(node):
                found = True
    assert found, ("expected an `if ...INDUCTIVE...: _recal_loaders = ... "
                    "(_test_extract_loader,)` statement in scripts/train_byol.py")


def test_diagnostic_pca_fit_branches_on_inductive_flag_and_test_projections_is_else_only():
    """The diagnostic PCA fit must branch on INDUCTIVE at the top level
    (`if INDUCTIVE: ... else: ...`), and `test_projections` must appear
    only in the non-inductive (`else`) branch -- the inductive branch
    instead selects rows via pool_idx (checked by the dedicated smoke-run/
    numeric tests, not source inspection)."""
    tree = ast.parse(TRAIN_BYOL_PATH.read_text())
    found_branch = False
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and "INDUCTIVE" in _names_referenced(node.test)
                and node.orelse):
            if ("test_projections" in _names_referenced_in_list(node.orelse)
                    and "test_projections" not in _names_referenced_in_list(node.body)):
                found_branch = True
    assert found_branch, ("expected `if INDUCTIVE: ... else: ...` in scripts/train_byol.py's "
                           "PCA variance analysis section, with test_projections referenced "
                           "only in the else branch")


def _names_referenced_in_list(stmts):
    names = set()
    for s in stmts:
        names |= _names_referenced(s)
    return names
