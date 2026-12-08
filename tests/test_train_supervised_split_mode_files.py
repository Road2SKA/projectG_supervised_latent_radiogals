"""Functional check: scripts/train_supervised.py's --split-mode
{legacy,tuning,final} each read exactly the intended split files -- in
particular, tuning mode never touches test_idx.npy. Mirrors
tests/test_train_head_split_mode_files.py's approach/fixtures exactly;
see that file for the full rationale.

train_supervised.py builds a real EfficientNet-B0 (ImageNet-pretrained,
already cached locally in this environment) each run, so these are slower
than train_head.py's equivalents -- kept to 2 virtual epochs via a
monkeypatched MAX_VIRTUAL_EPOCHS to bound that.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_supervised  # noqa: E402

TEST_SPLIT_FILENAMES = {"test_idx.npy"}


@pytest.fixture
def fixture_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(train_supervised, "MAX_VIRTUAL_EPOCHS", 2)
    monkeypatch.setattr(train_supervised, "PATIENCE", 1)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    # 30 sources, 89x89 (matches the real preprocessed image size), all
    # initial_pure (FRI/FRII) so nothing is dropped by filtering.
    n_total = 30
    labels = np.zeros((n_total, 20), dtype=np.int64)
    labels[:15, 0] = 1
    labels[15:, 1] = 1
    np.save(data_dir / "labels_filtered.npy", labels)

    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, size=(n_total, 89, 89), dtype=np.uint8)
    np.save(data_dir / "images_filtered.npy", images)

    np.save(splits_dir / "train_sub_idx.npy", np.arange(3, 20))
    np.save(splits_dir / "val_idx.npy", np.array([0, 1, 2]))
    np.save(splits_dir / "earlystop_tuning_idx_f1.npy", np.array([0, 1, 2]))
    np.save(splits_dir / "train_tuning_idx_f1.npy", np.arange(3, 16))
    np.save(splits_dir / "val_idx_f1.npy", np.array([16, 17, 18, 19]))
    np.save(splits_dir / "earlystop_final_idx_f1.npy", np.array([0, 1, 2, 3]))
    np.save(splits_dir / "train_final_idx_f1.npy", np.arange(4, 20))
    np.save(splits_dir / "test_idx.npy", np.arange(20, 30))

    return dict(data_dir=data_dir, splits_dir=splits_dir)


@pytest.fixture
def load_recorder(monkeypatch):
    calls = []
    original_load = np.load

    def recording_load(path, *a, **kw):
        calls.append(Path(path).name)
        return original_load(path, *a, **kw)

    monkeypatch.setattr(train_supervised.np, "load", recording_load)
    return calls


def _run(fixture_dirs, out_dir, extra_args):
    argv = [
        "train_supervised.py",
        "--splits-dir", str(fixture_dirs["splits_dir"]),
        "--aug", "off",
        "--lr", "1e-3",
        "--wd", "0.0",
        "--seed", "1",
        "--data-dir", str(fixture_dirs["data_dir"]),
        "--out-dir", str(out_dir),
    ] + extra_args
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_supervised.main()
    finally:
        sys.argv = old_argv


def test_tuning_mode_reads_tuning_and_val_never_test(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run1"
    _run(fixture_dirs, out_dir, ["--split-mode", "tuning", "--f", "1"])

    assert "train_tuning_idx_f1.npy" in load_recorder
    assert "earlystop_tuning_idx_f1.npy" in load_recorder
    assert "val_idx_f1.npy" in load_recorder
    assert not (set(load_recorder) & TEST_SPLIT_FILENAMES), (
        f"tuning mode touched test files: {load_recorder}")
    assert "train_sub_idx.npy" not in load_recorder
    assert "train_final_idx_f1.npy" not in load_recorder

    config = json.loads((out_dir / "config.json").read_text())
    assert config["split_mode"] == "tuning"
    assert config["n_train"] == 13
    assert config["n_monitor"] == 3
    assert config["n_val"] == 4


def test_final_mode_never_reads_test_without_eval_test(fixture_dirs, load_recorder, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "production_nested_seed2" / "run1"
    _run(fixture_dirs, out_dir, ["--split-mode", "final", "--f", "1"])

    assert "train_final_idx_f1.npy" in load_recorder
    assert "earlystop_final_idx_f1.npy" in load_recorder
    assert not (set(load_recorder) & TEST_SPLIT_FILENAMES)
    assert "val_idx_f1.npy" not in load_recorder


def test_tuning_mode_refuses_eval_test(fixture_dirs, tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_refused"
    with pytest.raises(SystemExit):
        _run(fixture_dirs, out_dir, ["--split-mode", "tuning", "--f", "1", "--eval-test"])
    assert not out_dir.exists()
