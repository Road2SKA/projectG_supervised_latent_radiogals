"""Functional check: scripts/train_head.py's --split-mode {legacy,tuning,final}
each read exactly the intended split files -- in particular, tuning mode
never touches test_idx.npy/test_index.npy/test_{encodings,projections}.npy.

train_head.py has no top-level side effects (everything lives inside
main(), guarded by `if __name__ == "__main__":`), so it's safe to import
directly and call main() against a tiny synthetic fixture on disk, with
np.load wrapped to record every path it's actually asked to open -- this
checks real file-access behaviour, not just the source text.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_head  # noqa: E402

TEST_SPLIT_FILENAMES = {"test_idx.npy", "test_index.npy", "test_encodings.npy", "test_projections.npy"}


@pytest.fixture
def fixture_dirs(tmp_path, monkeypatch):
    """Builds a tiny synthetic labels/embeddings/splits tree and keeps
    training fast (MAX_VIRTUAL_EPOCHS/PATIENCE monkeypatched tiny)."""
    monkeypatch.setattr(train_head, "MAX_VIRTUAL_EPOCHS", 2)
    monkeypatch.setattr(train_head, "PATIENCE", 1)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    run_dir = tmp_path / "run"
    byol_dir = run_dir / "data" / "byol"
    byol_dir.mkdir(parents=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    # 30 sources total: 0-19 labelled pool, 20-29 test. Every row pure
    # initial_pure (FRI or FRII) so nothing gets dropped by filtering --
    # keeps row-index bookkeeping simple to reason about in this test.
    n_total = 30
    labels = np.zeros((n_total, 20), dtype=np.int64)
    labels[:15, 0] = 1   # FRI
    labels[15:, 1] = 1   # FRII
    np.save(data_dir / "labels_filtered.npy", labels)

    rng = np.random.default_rng(0)

    # train_index.npy: a non-trivial permutation of the labelled pool
    # (0..19), so the test only passes if row lookup goes through the
    # index map rather than assuming positional alignment.
    train_index = rng.permutation(20)
    np.save(byol_dir / "train_index.npy", train_index)
    np.save(byol_dir / "labelled_train_encodings.npy", rng.normal(size=(20, 4)).astype(np.float32))
    np.save(byol_dir / "labelled_train_projections.npy", rng.normal(size=(20, 3)).astype(np.float32))

    test_index = rng.permutation(np.arange(20, 30))
    np.save(byol_dir / "test_index.npy", test_index)
    np.save(byol_dir / "test_encodings.npy", rng.normal(size=(10, 4)).astype(np.float32))
    np.save(byol_dir / "test_projections.npy", rng.normal(size=(10, 3)).astype(np.float32))

    # legacy (--f omitted) files
    np.save(splits_dir / "train_sub_idx.npy", np.arange(3, 20))
    np.save(splits_dir / "val_idx.npy", np.array([0, 1, 2]))
    # tuning: earlystop_tuning + train_tuning == train_sub-equivalent [0..15)
    np.save(splits_dir / "earlystop_tuning_idx_f1.npy", np.array([0, 1, 2]))
    np.save(splits_dir / "train_tuning_idx_f1.npy", np.arange(3, 16))
    np.save(splits_dir / "val_idx_f1.npy", np.array([16, 17, 18, 19]))
    # final: earlystop_final + train_final == train_sub u val == [0..20)
    np.save(splits_dir / "earlystop_final_idx_f1.npy", np.array([0, 1, 2, 3]))
    np.save(splits_dir / "train_final_idx_f1.npy", np.arange(4, 20))
    np.save(splits_dir / "test_idx.npy", np.arange(20, 30))

    return dict(data_dir=data_dir, run_dir=run_dir, splits_dir=splits_dir)


@pytest.fixture
def load_recorder(monkeypatch):
    """Wraps train_head.np.load to record every path it's asked to open,
    while still delegating to the real numpy.load."""
    calls = []
    original_load = np.load

    def recording_load(path, *a, **kw):
        calls.append(Path(path).name)
        return original_load(path, *a, **kw)

    monkeypatch.setattr(train_head.np, "load", recording_load)
    return calls


def _run(fixture_dirs, out_dir, extra_args):
    argv = [
        "train_head.py",
        "--run-dir", str(fixture_dirs["run_dir"]),
        "--splits-dir", str(fixture_dirs["splits_dir"]),
        "--input", "encoder",
        "--hidden", "",
        "--aug", "off",
        "--lr", "1e-3",
        "--wd", "0.0",
        "--seed", "1",
        "--data-dir", str(fixture_dirs["data_dir"]),
        "--out-dir", str(out_dir),
    ] + extra_args
    import sys as _sys
    old_argv = _sys.argv
    _sys.argv = argv
    try:
        train_head.main()
    finally:
        _sys.argv = old_argv


def test_legacy_mode_reads_only_train_sub_and_val(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_seed1" / "run1"
    _run(fixture_dirs, out_dir, [])

    assert "train_sub_idx.npy" in load_recorder
    assert "val_idx.npy" in load_recorder
    assert not (set(load_recorder) & TEST_SPLIT_FILENAMES), (
        f"legacy mode (no --eval-test) touched test files: {load_recorder}")

    val_metrics = json.loads((out_dir / "val_metrics.json").read_text())
    assert val_metrics["best_epoch"] >= 1


def test_tuning_mode_reads_tuning_and_val_never_test(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run1"
    _run(fixture_dirs, out_dir, ["--split-mode", "tuning", "--f", "1"])

    assert "train_tuning_idx_f1.npy" in load_recorder
    assert "earlystop_tuning_idx_f1.npy" in load_recorder
    assert "val_idx_f1.npy" in load_recorder
    assert not (set(load_recorder) & TEST_SPLIT_FILENAMES), (
        f"tuning mode touched test files: {load_recorder}")
    # must not read the legacy/final files either
    assert "train_sub_idx.npy" not in load_recorder
    assert "earlystop_final_idx_f1.npy" not in load_recorder
    assert "train_final_idx_f1.npy" not in load_recorder

    config = json.loads((out_dir / "config.json").read_text())
    assert config["split_mode"] == "tuning"
    assert config["n_train"] == 13          # train_tuning: indices 3..15
    assert config["n_monitor"] == 3         # earlystop_tuning: indices 0,1,2
    assert config["n_val"] == 4             # report == val_idx_f1: indices 16..19


def test_final_mode_reads_final_split_never_test_without_eval_test(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "production_nested_seed2" / "run1"
    _run(fixture_dirs, out_dir, ["--split-mode", "final", "--f", "1"])

    assert "train_final_idx_f1.npy" in load_recorder
    assert "earlystop_final_idx_f1.npy" in load_recorder
    assert not (set(load_recorder) & TEST_SPLIT_FILENAMES), (
        f"final mode without --eval-test touched test files: {load_recorder}")
    assert "val_idx_f1.npy" not in load_recorder  # no separate selection split in final mode

    config = json.loads((out_dir / "config.json").read_text())
    assert config["n_train"] == 16    # train_final: indices 4..19
    assert config["n_monitor"] == 4   # earlystop_final: indices 0..3
    assert config["n_val"] == 4       # report == monitor in final mode


def test_final_mode_with_eval_test_does_read_test_files(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "production_nested_seed2" / "run2"
    _run(fixture_dirs, out_dir, ["--split-mode", "final", "--f", "1", "--eval-test"])

    assert {"test_idx.npy", "test_index.npy", "test_encodings.npy"} <= set(load_recorder)
    assert (out_dir / "test_metrics.json").exists()


def test_tuning_mode_refuses_eval_test(fixture_dirs, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_refused"
    with pytest.raises(SystemExit):
        _run(fixture_dirs, out_dir, ["--split-mode", "tuning", "--f", "1", "--eval-test"])
    assert not out_dir.exists()


def test_tuning_and_final_require_f(fixture_dirs, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    for mode in ("tuning", "final"):
        out_dir = tmp_path / "outputs" / "grids_nested_seed2" / f"run_no_f_{mode}"
        with pytest.raises(SystemExit):
            _run(fixture_dirs, out_dir, ["--split-mode", mode])


def test_byol_subdir_name_defaults_to_byol(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_seed1" / "run_default_subdir"
    _run(fixture_dirs, out_dir, [])
    assert (out_dir / "val_metrics.json").exists()
    config = json.loads((out_dir / "config.json").read_text())
    assert config["byol_subdir_name"] == "byol"


def test_byol_subdir_name_override_reads_only_the_override_dir(tmp_path, monkeypatch):
    """Only populates data/byol_preciseBN/, not data/byol/ -- if train_head
    ignored --byol-subdir-name and fell back to the default, this would
    crash with FileNotFoundError instead of completing."""
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    monkeypatch.setattr(train_head, "MAX_VIRTUAL_EPOCHS", 2)
    monkeypatch.setattr(train_head, "PATIENCE", 1)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    run_dir = tmp_path / "run"
    alt_dir = run_dir / "data" / "byol_preciseBN"
    alt_dir.mkdir(parents=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    labels = np.zeros((30, 20), dtype=np.int64)
    labels[:15, 0] = 1
    labels[15:, 1] = 1
    np.save(data_dir / "labels_filtered.npy", labels)

    rng = np.random.default_rng(2)
    train_index = rng.permutation(20)
    np.save(alt_dir / "train_index.npy", train_index)
    np.save(alt_dir / "labelled_train_encodings.npy", rng.normal(size=(20, 4)).astype(np.float32))
    np.save(alt_dir / "labelled_train_projections.npy", rng.normal(size=(20, 3)).astype(np.float32))

    np.save(splits_dir / "train_sub_idx.npy", np.arange(3, 20))
    np.save(splits_dir / "val_idx.npy", np.array([0, 1, 2]))

    out_dir = tmp_path / "outputs" / "grids_seed1" / "run_alt_subdir"
    argv = [
        "train_head.py",
        "--run-dir", str(run_dir),
        "--byol-subdir-name", "byol_preciseBN",
        "--splits-dir", str(splits_dir),
        "--input", "encoder",
        "--hidden", "",
        "--aug", "off",
        "--lr", "1e-3",
        "--wd", "0.0",
        "--seed", "1",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_head.main()
    finally:
        sys.argv = old_argv

    assert (out_dir / "val_metrics.json").exists()
    config = json.loads((out_dir / "config.json").read_text())
    assert config["byol_subdir_name"] == "byol_preciseBN"


def test_minimal_outputs_skips_history_and_probs_keeps_metrics(fixture_dirs, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_minimal"
    _run(fixture_dirs, out_dir, ["--minimal-outputs", "--split-mode", "final", "--f", "1", "--eval-test"])

    assert (out_dir / "config.json").exists()
    assert (out_dir / "val_metrics.json").exists()
    assert (out_dir / "test_metrics.json").exists()
    assert not (out_dir / "history.json").exists()
    assert not (out_dir / "val_probs.npy").exists()
    assert not (out_dir / "test_probs.npy").exists()


def test_without_minimal_outputs_still_writes_history_and_probs(fixture_dirs, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_full"
    _run(fixture_dirs, out_dir, ["--split-mode", "final", "--f", "1", "--eval-test"])

    assert (out_dir / "history.json").exists()
    assert (out_dir / "val_probs.npy").exists()
    assert (out_dir / "test_probs.npy").exists()
