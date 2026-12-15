"""Tests for scripts/recalibrate_bn.py, on a tiny synthetic model (not the
real BYOLEfficientNetB0 -- that downloads ImageNet weights on first use and
is heavy to forward-pass repeatedly; these tests exercise the exact same
mechanism -- online_encoder/target_encoder-shaped BatchNorm reset +
cumulative-average recalibration -- on a model cheap enough to run on CPU
in milliseconds).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import recalibrate_bn as rbn  # noqa: E402


class _FakeEncoder(nn.Module):
    """Flatten -> Linear -> BatchNorm2d-shaped stand-in: takes (B,1,H,W)
    "images" (matching UnlabelledBYOLDataset's (1,H,W) per-sample shape)
    and returns an (B, D) representation, same signature as
    model.online_encoder(x) -> (B, 1280) in the real model."""
    def __init__(self, img_size=4, out_dim=6):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(img_size * img_size, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x):
        return self.bn(self.linear(self.flatten(x)))


class _FakeProjector(nn.Module):
    def __init__(self, in_dim=6, out_dim=3):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x):
        return self.bn(self.linear(x))


class _FakeBYOLModel(nn.Module):
    """Mirrors BYOLEfficientNetB0's attribute names exactly
    (online_encoder, online_projector, target_encoder, target_projector)
    so recalibrate_bn.py's functions -- which only ever touch
    model.online_encoder/model.online_projector by name -- work unchanged."""
    def __init__(self, img_size=4):
        super().__init__()
        self.online_encoder = _FakeEncoder(img_size)
        self.online_projector = _FakeProjector()
        self.target_encoder = _FakeEncoder(img_size)
        self.target_projector = _FakeProjector()


def _corrupt_bn(module, mean_val, var_val):
    """Sets every BatchNorm's running_mean/running_var to an obviously-
    wrong sentinel, simulating drift."""
    for m in module.modules():
        if isinstance(m, rbn._BN_TYPES):
            m.running_mean.fill_(mean_val)
            m.running_var.fill_(var_val)
            m.momentum = 0.1  # back to the normal (non-cumulative) EMA mode


@pytest.fixture
def fake_model():
    torch.manual_seed(0)
    model = _FakeBYOLModel(img_size=4)
    _corrupt_bn(model.online_encoder, mean_val=999.0, var_val=0.001)
    _corrupt_bn(model.online_projector, mean_val=999.0, var_val=0.001)
    _corrupt_bn(model.target_encoder, mean_val=-123.0, var_val=7.0)
    _corrupt_bn(model.target_projector, mean_val=-123.0, var_val=7.0)
    return model


def test_reset_and_enable_cumulative_bn_resets_stats_and_momentum(fake_model):
    touched = rbn.reset_and_enable_cumulative_bn(fake_model.online_encoder)
    touched += rbn.reset_and_enable_cumulative_bn(fake_model.online_projector)

    assert len(touched) == 2  # one BN in the fake encoder, one in the fake projector
    for m in touched:
        assert torch.equal(m.running_mean, torch.zeros_like(m.running_mean))
        assert torch.equal(m.running_var, torch.ones_like(m.running_var))
        assert m.momentum is None
        assert m.num_batches_tracked.item() == 0


def test_reset_and_enable_cumulative_bn_never_touches_target_network(fake_model):
    rbn.reset_and_enable_cumulative_bn(fake_model.online_encoder)
    rbn.reset_and_enable_cumulative_bn(fake_model.online_projector)

    for m in fake_model.target_encoder.modules():
        if isinstance(m, rbn._BN_TYPES):
            assert torch.equal(m.running_mean, torch.full_like(m.running_mean, -123.0))
            assert torch.equal(m.running_var, torch.full_like(m.running_var, 7.0))
            assert m.momentum == 0.1
    for m in fake_model.target_projector.modules():
        if isinstance(m, rbn._BN_TYPES):
            assert torch.equal(m.running_mean, torch.full_like(m.running_mean, -123.0))
            assert m.momentum == 0.1


def test_recalibrate_running_stats_match_true_population_moments(fake_model):
    rbn.reset_and_enable_cumulative_bn(fake_model.online_encoder)
    rbn.reset_and_enable_cumulative_bn(fake_model.online_projector)

    # batch_size >= n: a SINGLE batch, deliberately. PyTorch's momentum=None
    # cumulative running_var is an average of each batch's OWN (unbiased)
    # variance around its OWN batch mean -- with more than one batch this
    # ignores the between-batch-mean term (law of total variance), so it
    # will NOT exactly equal a one-shot population variance even with
    # equal batch sizes. With exactly one batch there is no such
    # decomposition to ignore, so this is the one case where an exact
    # match against a one-shot oracle is actually expected -- see
    # test_recalibrate_ragged_last_batch_is_a_known_approximation and
    # test_recalibrate_is_robust_to_full_batch_size for the multi-batch
    # behaviour this intentionally sidesteps.
    rng = np.random.default_rng(0)
    n = 256
    images = rng.normal(loc=0.5, scale=0.2, size=(n, 4, 4)).astype(np.float32)
    pool_idx = np.arange(n)

    device = torch.device("cpu")
    n_seen = rbn.recalibrate(fake_model, images, pool_idx, batch_size=1000, device=device, workers=0)
    assert n_seen == n
    assert fake_model.training is False  # left in eval mode afterwards

    # Independently recompute the TRUE population mean/var of the encoder's
    # pre-BN linear output over the whole pool (eval-mode Linear is affine,
    # unaffected by BN's own train/eval state, so this is a clean oracle).
    with torch.no_grad():
        x = torch.from_numpy(images).unsqueeze(1)
        pre_bn = fake_model.online_encoder.linear(fake_model.online_encoder.flatten(x))
    true_mean = pre_bn.mean(dim=0)
    # PyTorch's running_var tracks the UNBIASED (ddof=1) batch variance.
    true_var = pre_bn.var(dim=0, unbiased=True)

    bn = fake_model.online_encoder.bn
    assert torch.allclose(bn.running_mean, true_mean, atol=1e-4)
    assert torch.allclose(bn.running_var, true_var, atol=1e-4)
    assert bn.num_batches_tracked.item() == 1


def test_recalibrate_ragged_last_batch_is_a_known_approximation(fake_model):
    """Documents (rather than "fixes") the ragged-last-batch behaviour:
    with an UNEVEN batch size, the cumulative average over-weights the
    smaller last batch per-sample relative to the true population mean --
    small in practice (the ragged batch is rarely tiny relative to
    batch_size=512 against a pool of thousands) but non-zero, and
    identical to what torchvision's own update_bn() would give."""
    rbn.reset_and_enable_cumulative_bn(fake_model.online_encoder)
    rbn.reset_and_enable_cumulative_bn(fake_model.online_projector)

    rng = np.random.default_rng(2)
    n = 237  # NOT a multiple of 32 -- one ragged batch of 13
    images = rng.normal(loc=0.5, scale=0.2, size=(n, 4, 4)).astype(np.float32)
    pool_idx = np.arange(n)
    device = torch.device("cpu")

    rbn.recalibrate(fake_model, images, pool_idx, batch_size=32, device=device, workers=0)

    with torch.no_grad():
        x = torch.from_numpy(images).unsqueeze(1)
        pre_bn = fake_model.online_encoder.linear(fake_model.online_encoder.flatten(x))
    true_mean = pre_bn.mean(dim=0)

    bn = fake_model.online_encoder.bn
    # Close, but NOT exactly equal -- the point of this test.
    assert torch.allclose(bn.running_mean, true_mean, atol=0.1)
    assert not torch.allclose(bn.running_mean, true_mean, atol=1e-6)


def test_recalibrate_mean_is_robust_to_batch_grouping(fake_model):
    """A single big batch must give the exact same cumulative MEAN as
    several EQUAL-sized smaller batches -- an equally-weighted mean of
    equal-sized batch means is just the overall mean, by linearity. The
    running_var is deliberately NOT compared here: PyTorch's cumulative
    running_var averages each batch's own unbiased variance around its
    OWN batch mean, which (law of total variance) omits the between-
    batch-mean term whenever there is more than one batch -- so one big
    batch and several smaller ones do NOT give the same running_var even
    when every batch is the same size. Only num_batches_tracked==1 (the
    test above) avoids that decomposition."""
    rng = np.random.default_rng(1)
    n = 48  # == 6 * 8, divides evenly by the smaller batch_size below
    images = rng.normal(size=(n, 4, 4)).astype(np.float32)
    pool_idx = np.arange(n)
    device = torch.device("cpu")

    torch.manual_seed(42)
    model_a = _FakeBYOLModel(img_size=4)
    rbn.reset_and_enable_cumulative_bn(model_a.online_encoder)
    rbn.reset_and_enable_cumulative_bn(model_a.online_projector)
    rbn.recalibrate(model_a, images, pool_idx, batch_size=8, device=device, workers=0)

    torch.manual_seed(42)
    model_b = _FakeBYOLModel(img_size=4)
    rbn.reset_and_enable_cumulative_bn(model_b.online_encoder)
    rbn.reset_and_enable_cumulative_bn(model_b.online_projector)
    rbn.recalibrate(model_b, images, pool_idx, batch_size=1000, device=device, workers=0)

    assert torch.allclose(model_a.online_encoder.bn.running_mean,
                           model_b.online_encoder.bn.running_mean, atol=1e-4)
    assert torch.allclose(model_a.online_projector.bn.running_mean,
                           model_b.online_projector.bn.running_mean, atol=1e-4)


def test_load_pool_dataset_indices_unions_and_dedupes(tmp_path):
    byol_dir = tmp_path / "data" / "byol"
    byol_dir.mkdir(parents=True)
    np.save(byol_dir / "train_index.npy", np.array([1, 2, 3]))
    np.save(byol_dir / "unlabelled_index.npy", np.array([3, 4, 5]))
    np.save(byol_dir / "test_index.npy", np.array([5, 6]))

    pool = rbn.load_pool_dataset_indices(byol_dir)
    assert sorted(pool.tolist()) == [1, 2, 3, 4, 5, 6]


def test_load_pool_dataset_indices_f1_run_without_unlabelled_file(tmp_path):
    byol_dir = tmp_path / "data" / "byol"
    byol_dir.mkdir(parents=True)
    np.save(byol_dir / "train_index.npy", np.array([1, 2, 3]))
    np.save(byol_dir / "test_index.npy", np.array([4, 5]))
    # no unlabelled_index.npy -- the normal f=1 case

    pool = rbn.load_pool_dataset_indices(byol_dir)
    assert sorted(pool.tolist()) == [1, 2, 3, 4, 5]


def test_load_pool_dataset_indices_raises_if_nothing_found(tmp_path):
    byol_dir = tmp_path / "data" / "byol"
    byol_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        rbn.load_pool_dataset_indices(byol_dir)


def _make_three_index_files(tmp_path):
    byol_dir = tmp_path / "data" / "byol"
    byol_dir.mkdir(parents=True)
    np.save(byol_dir / "train_index.npy", np.array([1, 2, 3]))
    np.save(byol_dir / "unlabelled_index.npy", np.array([4, 5]))
    np.save(byol_dir / "test_index.npy", np.array([6, 7, 8]))
    return byol_dir


def test_load_pool_dataset_indices_has_no_include_test_param_any_more():
    """--inductive pools are NEVER reconstructed from train/unlabelled/
    test index files (see resolve_recalibration_pool) -- the include_test
    toggle this function briefly had is gone; it always reads all three."""
    import inspect
    sig = inspect.signature(rbn.load_pool_dataset_indices)
    assert list(sig.parameters) == ["byol_dir"]


def test_resolve_recalibration_pool_non_inductive_matches_load_pool_dataset_indices(tmp_path):
    """Non-inductive checkpoints (key absent, or explicitly False) behave
    EXACTLY as before this flag existed: train_index u unlabelled_index u
    test_index, via load_pool_dataset_indices() -- same function, same
    three files, nothing read from pretrain_pool_index.npy at all."""
    byol_dir = _make_three_index_files(tmp_path)
    expected = sorted(rbn.load_pool_dataset_indices(byol_dir).tolist())
    for cfg in ({}, {"inductive": False}):
        pool = rbn.resolve_recalibration_pool(cfg, byol_dir)
        assert sorted(pool.tolist()) == expected == [1, 2, 3, 4, 5, 6, 7, 8]


def test_resolve_recalibration_pool_inductive_reads_pretrain_pool_index_exactly(tmp_path):
    """--inductive=True must read byol_dir/pretrain_pool_index.npy VERBATIM
    -- even if its contents disagree with train/unlabelled/test_index.npy
    (simulating --pool-exclude-file having removed val/earlystop images
    that are still, correctly, present in train_index.npy for scoring)."""
    byol_dir = _make_three_index_files(tmp_path)
    # Deliberately NOT the same as train_index u unlabelled_index u test_index
    # (which would be [1..8]) -- e.g. images 2 and 5 pool-excluded.
    np.save(byol_dir / "pretrain_pool_index.npy", np.array([1, 3, 4]))

    pool = rbn.resolve_recalibration_pool({"inductive": True}, byol_dir)
    assert sorted(pool.tolist()) == [1, 3, 4]


def test_resolve_recalibration_pool_inductive_without_saved_pool_file_raises(tmp_path):
    """Never falls back to rebuilding from train/unlabelled/test_index.npy
    -- a missing pretrain_pool_index.npy on an inductive checkpoint is a
    hard error, even though the three index files are right there."""
    byol_dir = _make_three_index_files(tmp_path)
    assert not (byol_dir / "pretrain_pool_index.npy").exists()
    with pytest.raises(FileNotFoundError):
        rbn.resolve_recalibration_pool({"inductive": True}, byol_dir)
