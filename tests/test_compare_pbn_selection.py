"""Tests for scripts/compare_pbn_selection.py against tiny fake
selection_<group>_fold<i>.json trees -- never touches the real
grids_nested_seed2[_pbn]/ trees."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_pbn_selection as cps  # noqa: E402


def _write(grid_dir, group, fold, selected_config, best_f1):
    grid_dir.mkdir(parents=True, exist_ok=True)
    with open(grid_dir / f"selection_{group}_fold{fold}.json", "w") as fh:
        json.dump({"group": group, "fold": fold, "selected_config": selected_config,
                    "best_f1": best_f1}, fh)


def test_unchanged_selection_reported_as_same(tmp_path):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    _write(old_dir, "Linear_encoder", 0, "cfgA", 0.70)
    _write(new_dir, "Linear_encoder", 0, "cfgA", 0.71)

    rows = cps.compare(old_dir, new_dir, ["Linear_encoder"], [0])
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "BOTH"
    assert row["changed"] is False
    assert row["old_selected"] == row["new_selected"] == "cfgA"
    assert row["delta_f1"] == pytest.approx(0.01)


def test_changed_selection_is_flagged(tmp_path):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    _write(old_dir, "KNN_encoder", 1, "knn_k5", 0.50)
    _write(new_dir, "KNN_encoder", 1, "knn_k20", 0.65)

    rows = cps.compare(old_dir, new_dir, ["KNN_encoder"], [1])
    row = rows[0]
    assert row["changed"] is True
    assert row["old_selected"] == "knn_k5"
    assert row["new_selected"] == "knn_k20"
    assert row["delta_f1"] == pytest.approx(0.15)


def test_old_only_and_new_only_reported_distinctly(tmp_path):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    _write(old_dir, "MLP1_encoder", 2, "cfgX", 0.60)
    # fold 3: only the new side has a selection (e.g. a fold that only just
    # finished the pbn grid).
    _write(new_dir, "MLP1_encoder", 3, "cfgY", 0.80)

    rows = cps.compare(old_dir, new_dir, ["MLP1_encoder"], [2, 3])
    by_fold = {r["fold"]: r for r in rows}
    assert by_fold[2]["status"] == "OLD_ONLY"
    assert by_fold[3]["status"] == "NEW_ONLY"


def test_cells_missing_on_both_sides_are_omitted(tmp_path):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)

    rows = cps.compare(old_dir, new_dir, ["RF_projection"], [4])
    assert rows == []


def test_main_writes_csv_and_errors_if_nothing_found(tmp_path, capsys):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    _write(old_dir, "Linear_encoder", 0, "cfgA", 0.70)
    _write(new_dir, "Linear_encoder", 0, "cfgB", 0.75)
    out_csv = tmp_path / "diff.csv"

    sys.argv = ["compare_pbn_selection.py", "--old-dir", str(old_dir),
                "--new-dir", str(new_dir), "--groups", "Linear_encoder",
                "--folds", "0", "--out-csv", str(out_csv)]
    cps.main()
    assert out_csv.is_file()
    assert "CHANGED" in capsys.readouterr().out

    empty_old, empty_new = tmp_path / "empty_old", tmp_path / "empty_new"
    empty_old.mkdir()
    empty_new.mkdir()
    sys.argv = ["compare_pbn_selection.py", "--old-dir", str(empty_old),
                "--new-dir", str(empty_new), "--groups", "Linear_encoder", "--folds", "0"]
    with pytest.raises(SystemExit, match="no selection"):
        cps.main()
