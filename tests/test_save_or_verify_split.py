"""Unit tests for train_byol.py's _save_or_verify_split helper.

scripts/train_byol.py has no `if __name__ == "__main__":` guard — it runs
argparse and loads data at import time — so it can't be imported directly
in a test. Instead we pull just the `_save_or_verify_split` function's
source out of the file via `ast` and exec it in an isolated namespace.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

TRAIN_BYOL = Path(__file__).resolve().parent.parent / "scripts" / "train_byol.py"


def _load_save_or_verify_split():
    source = TRAIN_BYOL.read_text()
    tree = ast.parse(source)
    func_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_save_or_verify_split"
    )
    func_src = ast.get_source_segment(source, func_node)
    namespace = {"np": np}
    exec(compile(func_src, str(TRAIN_BYOL), "exec"), namespace)
    return namespace["_save_or_verify_split"]


@pytest.fixture(scope="module")
def save_or_verify_split():
    return _load_save_or_verify_split()


def test_writes_when_file_is_missing(tmp_path, save_or_verify_split):
    path = tmp_path / "train_idx.npy"
    arr = np.array([3, 1, 4, 1, 5])

    save_or_verify_split(path, arr)

    assert path.exists()
    assert np.array_equal(np.load(path), arr)


def test_matching_existing_file_is_left_alone(tmp_path, save_or_verify_split):
    path = tmp_path / "train_idx.npy"
    arr = np.array([3, 1, 4, 1, 5])
    np.save(path, arr)
    mtime_before = path.stat().st_mtime_ns

    save_or_verify_split(path, arr.copy())

    assert path.stat().st_mtime_ns == mtime_before, "must not rewrite a matching file"
    assert np.array_equal(np.load(path), arr)


def test_mismatched_existing_file_raises_and_is_not_overwritten(tmp_path, save_or_verify_split):
    path = tmp_path / "train_idx.npy"
    original = np.array([3, 1, 4, 1, 5])
    np.save(path, original)

    with pytest.raises(AssertionError):
        save_or_verify_split(path, np.array([9, 9, 9, 9, 9]))

    assert np.array_equal(np.load(path), original), "file must be untouched after a failed verify"


def test_mismatched_shape_raises(tmp_path, save_or_verify_split):
    path = tmp_path / "train_idx.npy"
    np.save(path, np.array([1, 2, 3]))

    with pytest.raises(AssertionError):
        save_or_verify_split(path, np.array([1, 2, 3, 4]))
