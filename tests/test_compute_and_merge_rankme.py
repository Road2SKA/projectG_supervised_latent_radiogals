"""Tests for scripts/compute_rankme_before_after.py and
scripts/merge_rankme_csv.py, on tiny synthetic embedding arrays."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compute_rankme_before_after as crba  # noqa: E402
import merge_rankme_csv as mrc  # noqa: E402


def _write_arrays(byol_dir, rng, n=64, proj_dim=8, enc_dim=16):
    byol_dir.mkdir(parents=True, exist_ok=True)
    np.save(byol_dir / "labelled_train_projections.npy",
            rng.normal(size=(n, proj_dim)).astype(np.float32))
    np.save(byol_dir / "labelled_train_encodings.npy",
            rng.normal(size=(n, enc_dim)).astype(np.float32))


def test_standardized_rank_is_full_for_iid_gaussian_noise(tmp_path):
    rng = np.random.default_rng(0)
    byol_dir = tmp_path / "byol"
    _write_arrays(byol_dir, rng, n=500, proj_dim=8)
    rank = crba.standardized_rank(byol_dir / "labelled_train_projections.npy")
    # plenty of samples, independent dims -> rank should be close to the
    # full dimensionality, not collapsed.
    assert rank > 6.0


def test_standardized_rank_is_near_one_for_a_collapsed_array(tmp_path):
    rng = np.random.default_rng(0)
    n, d = 500, 8
    base = rng.normal(size=(n, 1)).astype(np.float32)
    collapsed = np.tile(base, (1, d)) + rng.normal(scale=1e-4, size=(n, d)).astype(np.float32)
    byol_dir = tmp_path / "byol"
    byol_dir.mkdir(parents=True)
    np.save(byol_dir / "labelled_train_projections.npy", collapsed)
    rank = crba.standardized_rank(byol_dir / "labelled_train_projections.npy")
    assert rank < 2.0


def test_main_writes_one_row_with_expected_fields(tmp_path, capsys):
    rng = np.random.default_rng(1)
    before_dir, after_dir = tmp_path / "byol", tmp_path / "byol_preciseBN"
    _write_arrays(before_dir, rng)
    _write_arrays(after_dir, rng)
    out_csv = tmp_path / "rows" / "mykey.csv"

    sys.argv = ["compute_rankme_before_after.py", "--key", "mykey", "--fold", "1",
                "--sw", "0.5", "--f", "1", "--before-dir", str(before_dir),
                "--after-dir", str(after_dir), "--out-csv", str(out_csv)]
    crba.main()

    assert out_csv.is_file()
    with open(out_csv) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["key"] == "mykey"
    assert rows[0]["fold"] == "1"
    assert set(rows[0]) == set(crba.FIELDNAMES)
    for col in ("proj_std_rank_before", "proj_std_rank_after",
                "enc_std_rank_before", "enc_std_rank_after"):
        assert float(rows[0][col]) > 0


def test_main_errors_clearly_on_missing_after_dir(tmp_path):
    rng = np.random.default_rng(2)
    before_dir = tmp_path / "byol"
    _write_arrays(before_dir, rng)
    out_csv = tmp_path / "rows" / "mykey.csv"

    sys.argv = ["compute_rankme_before_after.py", "--key", "mykey", "--fold", "1",
                "--sw", "0.5", "--f", "1", "--before-dir", str(before_dir),
                "--after-dir", str(tmp_path / "does_not_exist"), "--out-csv", str(out_csv)]
    with pytest.raises(SystemExit, match="missing"):
        crba.main()


def test_merge_concatenates_and_sorts_by_key(tmp_path):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    for key in ("zkey", "akey", "mkey"):
        with open(rows_dir / f"{key}.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=crba.FIELDNAMES)
            writer.writeheader()
            writer.writerow({"key": key, "fold": "0", "sw": "0.0", "f": "1",
                              "proj_std_rank_before": "1", "proj_std_rank_after": "2",
                              "enc_std_rank_before": "3", "enc_std_rank_after": "4"})

    out_csv = tmp_path / "summary.csv"
    rows = mrc.merge(rows_dir, out_csv, expected_count=3)
    assert [r["key"] for r in rows] == ["akey", "mkey", "zkey"]
    assert out_csv.is_file()
    with open(out_csv) as fh:
        written = list(csv.DictReader(fh))
    assert [r["key"] for r in written] == ["akey", "mkey", "zkey"]


def test_merge_warns_but_does_not_fail_if_fewer_than_expected(tmp_path, capsys):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    with open(rows_dir / "only.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=crba.FIELDNAMES)
        writer.writeheader()
        writer.writerow({"key": "only", "fold": "0", "sw": "0.0", "f": "1",
                          "proj_std_rank_before": "1", "proj_std_rank_after": "2",
                          "enc_std_rank_before": "3", "enc_std_rank_after": "4"})

    rows = mrc.merge(rows_dir, tmp_path / "summary.csv", expected_count=95)
    assert len(rows) == 1
    assert "WARNING" in capsys.readouterr().out


def test_merge_exits_if_rows_dir_empty(tmp_path):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    with pytest.raises(SystemExit, match="no row CSVs"):
        mrc.merge(rows_dir, tmp_path / "summary.csv")
