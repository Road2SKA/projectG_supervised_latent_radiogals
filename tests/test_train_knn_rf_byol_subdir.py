"""Functional check: scripts/train_knn_rf.py's --byol-subdir-name actually
controls which data/<name>/ dir embeddings are read from (mirrors
tests/test_train_head_split_mode_files.py's equivalent check for
train_head.py). Only populates data/byol_preciseBN/, not data/byol/, so a
run that ignored the flag and fell back to the default would crash with
FileNotFoundError instead of completing.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_knn_rf  # noqa: E402


def _build_fixture(tmp_path, byol_subdir_name):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    run_dir = tmp_path / "run"
    byol_dir = run_dir / "data" / byol_subdir_name
    byol_dir.mkdir(parents=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    labels = np.zeros((30, 20), dtype=np.int64)
    labels[:15, 0] = 1
    labels[15:, 1] = 1
    np.save(data_dir / "labels_filtered.npy", labels)

    rng = np.random.default_rng(3)
    train_index = rng.permutation(20)
    np.save(byol_dir / "train_index.npy", train_index)
    np.save(byol_dir / "labelled_train_encodings.npy", rng.normal(size=(20, 4)).astype(np.float32))
    np.save(byol_dir / "labelled_train_projections.npy", rng.normal(size=(20, 3)).astype(np.float32))

    np.save(splits_dir / "train_sub_idx.npy", np.arange(3, 20))
    np.save(splits_dir / "val_idx.npy", np.array([0, 1, 2]))

    return data_dir, run_dir, splits_dir


def _run(data_dir, run_dir, splits_dir, out_dir, byol_subdir_name):
    argv = [
        "train_knn_rf.py",
        "--run-dir", str(run_dir),
        "--byol-subdir-name", byol_subdir_name,
        "--splits-dir", str(splits_dir),
        "--input", "encoder",
        "--classifier", "knn",
        "--k", "3",
        "--weights", "uniform",
        "--seed", "1",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_knn_rf.main()
    finally:
        sys.argv = old_argv


def test_default_byol_subdir_name_is_byol(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    data_dir, run_dir, splits_dir = _build_fixture(tmp_path, "byol")
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_default"
    _run(data_dir, run_dir, splits_dir, out_dir, "byol")
    assert json.loads((out_dir / "val_metrics.json").read_text())
    config = json.loads((out_dir / "config.json").read_text())
    assert config["byol_subdir_name"] == "byol"


def test_override_reads_only_the_override_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    data_dir, run_dir, splits_dir = _build_fixture(tmp_path, "byol_preciseBN")
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_alt"
    _run(data_dir, run_dir, splits_dir, out_dir, "byol_preciseBN")
    assert json.loads((out_dir / "val_metrics.json").read_text())
    config = json.loads((out_dir / "config.json").read_text())
    assert config["byol_subdir_name"] == "byol_preciseBN"


def test_minimal_outputs_skips_val_probs_keeps_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    data_dir, run_dir, splits_dir = _build_fixture(tmp_path, "byol")
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_minimal"
    argv = [
        "train_knn_rf.py",
        "--run-dir", str(run_dir), "--byol-subdir-name", "byol",
        "--splits-dir", str(splits_dir), "--input", "encoder",
        "--classifier", "knn", "--k", "3", "--weights", "uniform",
        "--seed", "1", "--data-dir", str(data_dir), "--out-dir", str(out_dir),
        "--minimal-outputs",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_knn_rf.main()
    finally:
        sys.argv = old_argv

    assert (out_dir / "config.json").exists()
    assert (out_dir / "val_metrics.json").exists()
    assert not (out_dir / "val_probs.npy").exists()


def test_without_minimal_outputs_still_writes_val_probs(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    data_dir, run_dir, splits_dir = _build_fixture(tmp_path, "byol")
    out_dir = tmp_path / "outputs" / "grids_nested_seed2" / "run_full"
    _run(data_dir, run_dir, splits_dir, out_dir, "byol")
    assert (out_dir / "val_probs.npy").exists()
