"""Tests for scripts/check_nested_production.py against a small fake
outputs/production_nested_seed2/-shaped directory tree -- never touches
the real tree. Monkeypatches the module's small grid constants (FOLDS,
HEAD_GROUPS, etc.) down to a handful of values so the fake tree stays
tiny while exercising the real enumeration/completion/val-accuracy/
contamination logic unchanged.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_nested_production as cnp  # noqa: E402


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    """Shrinks every grid axis so head_cells()/supervised_cells()/
    knn_rf_cells() enumerate a small, hand-countable set:
      head_cells(): wsup(2) + fractions(2x2=4) + fri_vs_frii(2) + multilabel(2) = 10
                     (task,sw,f) combos x 2 groups (GA, GB) = 20 cells
      supervised_cells(): fractions(2) + fri_vs_frii(1) + multilabel(1) = 4 cells
      knn_rf_cells(): 2 sw x 2 groups = 4 cells
    x FOLDS=[0, 1] for each.
    """
    monkeypatch.setattr(cnp, "FOLDS", [0, 1])
    monkeypatch.setattr(cnp, "HEAD_GROUPS", ["GA", "GB"])
    monkeypatch.setattr(cnp, "KNN_RF_GROUPS", ["KA", "KB"])
    monkeypatch.setattr(cnp, "SW_VALUES_FULL", ["0.0", "0.1"])
    monkeypatch.setattr(cnp, "SW_VALUES_FRACTIONS", ["0.0", "0.1"])
    monkeypatch.setattr(cnp, "F_FRACTIONS", ["0.5", "1"])
    monkeypatch.setattr(cnp, "SUPERVISED_FRACTIONS", ["0.5", "1"])


def _write_run(run_dir, *, test_metrics=True, val_accuracy=None, backbone_run_dir=None,
               byol_subdir_name=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    if test_metrics:
        with open(run_dir / "test_metrics.json", "w") as fh:
            json.dump({"test_accuracy": 0.5, "test_macro_f1": 0.5, "n_test": 10}, fh)
    if val_accuracy is not None:
        with open(run_dir / "val_metrics.json", "w") as fh:
            json.dump({"val_accuracy": val_accuracy, "val_macro_f1": val_accuracy}, fh)
    if backbone_run_dir is not None or byol_subdir_name is not None:
        config = {}
        if backbone_run_dir is not None:
            config["run_dir"] = str(backbone_run_dir)
        if byol_subdir_name is not None:
            config["byol_subdir_name"] = byol_subdir_name
        with open(run_dir / "config.json", "w") as fh:
            json.dump(config, fh)


def _backbone_path(persist_root, config, sw, f, labelfix, fold):
    suffix = "_labelfix" if labelfix else ""
    return (persist_root / "outputs" / "final_byol" / "byol_runs" /
            f"{config}_sw{sw}_f{f}{suffix}" / "data_seed_2" / "training_seed_2" /
            f"cross_val_{fold}")


# =============================================================================
# completion
# =============================================================================
def test_completion_all_present(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    for fold in cnp.FOLDS:
        for task, group, sw, f, _label_set in cnp.head_cells():
            _write_run(cnp.head_run_dir(prod_dir, task, group, sw, f, fold))
        for task, f in cnp.supervised_cells():
            _write_run(cnp.supervised_run_dir(prod_dir, task, f, fold))
        for group, sw in cnp.knn_rf_cells():
            _write_run(cnp.knn_rf_run_dir(prod_dir, group, sw, fold))

    results = cnp.check_completion(prod_dir)
    assert results["heads"]["n_expected"] == 20 * 2
    assert results["heads"]["n_completed"] == results["heads"]["n_expected"]
    assert results["heads"]["missing"] == []
    assert results["supervised"]["n_expected"] == 4 * 2
    assert results["supervised"]["n_completed"] == results["supervised"]["n_expected"]
    assert results["knn_rf"]["n_expected"] == 4 * 2
    assert results["knn_rf"]["n_completed"] == results["knn_rf"]["n_expected"]


def test_completion_lists_missing_cell_by_path(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    all_head_cells = [(fold, *cell) for fold in cnp.FOLDS for cell in cnp.head_cells()]
    skip_fold, (skip_task, skip_group, skip_sw, skip_f, _ls) = all_head_cells[0][0], all_head_cells[0][1:]

    for fold, task, group, sw, f, _label_set in all_head_cells:
        if (fold, task, group, sw, f) == (skip_fold, skip_task, skip_group, skip_sw, skip_f):
            continue  # leave exactly this one incomplete
        _write_run(cnp.head_run_dir(prod_dir, task, group, sw, f, fold))

    results = cnp.check_completion(prod_dir)
    assert results["heads"]["n_completed"] == results["heads"]["n_expected"] - 1
    assert len(results["heads"]["missing"]) == 1
    expected_missing_dir = cnp.head_run_dir(prod_dir, skip_task, skip_group, skip_sw, skip_f, skip_fold)
    assert results["heads"]["missing"][0] == expected_missing_dir


# =============================================================================
# val-accuracy table
# =============================================================================
def test_val_accuracy_sw0_has_no_old_new_distinction(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    for fold in cnp.FOLDS:
        for task, group, sw, f, _label_set in cnp.head_cells():
            if sw != "0.0":
                continue
            # sw=0.0 never gets a _labelfix suffix -- old path IS the only path.
            _write_run(cnp.head_run_dir(prod_dir, task, group, sw, f, fold), val_accuracy=0.80)

    by_sw = cnp.tabulate_val_accuracy(prod_dir)
    # sw=0.0 (task,f) combos: wsup(1) + fractions(2) + fri_vs_frii(1) + multilabel(1)
    # = 5, x 2 groups (GA, GB) x 2 folds = 20.
    assert len(by_sw["0.0"]["old"]) == 5 * 2 * 2
    assert all(v == pytest.approx(0.80) for v in by_sw["0.0"]["old"])
    # sw=0.1 untouched here -- nothing written, so both lists empty.
    assert by_sw["0.1"]["old"] == []
    assert by_sw["0.1"]["new"] == []


def test_val_accuracy_old_vs_new_labelfix_split(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    old_dir = prod_dir / task / group / f"sw{sw}_f{f}" / f"cross_val_{fold}"
    new_dir = prod_dir / task / group / f"sw{sw}_f{f}_labelfix" / f"cross_val_{fold}"
    _write_run(old_dir, val_accuracy=0.98)   # contaminated early-stop accuracy
    _write_run(new_dir, val_accuracy=0.80)   # corrected

    by_sw = cnp.tabulate_val_accuracy(prod_dir)
    assert by_sw["0.1"]["old"] == [pytest.approx(0.98)]
    assert by_sw["0.1"]["new"] == [pytest.approx(0.80)]


# =============================================================================
# contamination check
# =============================================================================
def test_contamination_flags_prelabelfix_sw_gt_0_backbone(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    persist_root = tmp_path
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    # Result sits at the OLD (un-suffixed) path but, critically, the check
    # reads config.json's OWN run_dir -- not the result path's name --
    # so build a backbone path with sw=0.1 and NO _labelfix suffix.
    bad_backbone = _backbone_path(persist_root, "cfgX", sw, f, labelfix=False, fold=fold)
    run_dir = prod_dir / task / group / f"sw{sw}_f{f}" / f"cross_val_{fold}"
    _write_run(run_dir, backbone_run_dir=bad_backbone)

    flagged = cnp.check_contamination(prod_dir)
    assert len(flagged) == 1
    assert flagged[0][0] == run_dir
    assert "pre-labelfix" in flagged[0][2]


def test_contamination_does_not_flag_labelfix_backbone(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    persist_root = tmp_path
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    good_backbone = _backbone_path(persist_root, "cfgX", sw, f, labelfix=True, fold=fold)
    run_dir = prod_dir / task / group / f"sw{sw}_f{f}_labelfix" / f"cross_val_{fold}"
    _write_run(run_dir, backbone_run_dir=good_backbone)

    flagged = cnp.check_contamination(prod_dir)
    assert flagged == []


# =============================================================================
# byol-subdir check
# =============================================================================
def test_byol_subdir_flags_mismatch_against_expected(tmp_path):
    prod_dir = tmp_path / "final_classifiers"
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    run_dir = cnp.head_run_dir(prod_dir, task, group, sw, f, fold)
    _write_run(run_dir, byol_subdir_name="byol")  # should be byol_preciseBN

    flagged = cnp.check_byol_subdir(prod_dir, "byol_preciseBN")
    assert flagged == [(run_dir, "byol")]


def test_byol_subdir_does_not_flag_matching_value(tmp_path):
    prod_dir = tmp_path / "final_classifiers"
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    run_dir = cnp.head_run_dir(prod_dir, task, group, sw, f, fold)
    _write_run(run_dir, byol_subdir_name="byol_preciseBN")

    flagged = cnp.check_byol_subdir(prod_dir, "byol_preciseBN")
    assert flagged == []


def test_byol_subdir_missing_field_treated_as_legacy_byol(tmp_path):
    """Results from before --byol-subdir-name/this config.json field
    existed have no "byol_subdir_name" key at all -- must not be flagged
    when auditing against the default expectation."""
    prod_dir = tmp_path / "production_nested_seed2"
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.1", "1"

    run_dir = cnp.head_run_dir(prod_dir, task, group, sw, f, fold)
    _write_run(run_dir, backbone_run_dir="irrelevant")  # config.json with no byol_subdir_name key

    flagged = cnp.check_byol_subdir(prod_dir, "byol")
    assert flagged == []

    # but IS flagged if the expectation is something else (legacy == "byol" only).
    flagged = cnp.check_byol_subdir(prod_dir, "byol_preciseBN")
    assert flagged == [(run_dir, "byol")]


def test_byol_subdir_covers_knn_rf_cells_too(tmp_path):
    prod_dir = tmp_path / "final_classifiers"
    fold = cnp.FOLDS[0]
    group, sw = "KA", "0.1"

    run_dir = cnp.knn_rf_run_dir(prod_dir, group, sw, fold)
    _write_run(run_dir, byol_subdir_name="byol")

    flagged = cnp.check_byol_subdir(prod_dir, "byol_preciseBN")
    assert flagged == [(run_dir, "byol")]


def test_contamination_does_not_flag_sw0_backbone_regardless_of_suffix(tmp_path):
    prod_dir = tmp_path / "production_nested_seed2"
    persist_root = tmp_path
    fold = cnp.FOLDS[0]
    task, group, sw, f = "wsup", "GA", "0.0", "1"

    sw0_backbone = _backbone_path(persist_root, "cfgX", sw, f, labelfix=False, fold=fold)
    run_dir = prod_dir / task / group / f"sw{sw}_f{f}" / f"cross_val_{fold}"
    _write_run(run_dir, backbone_run_dir=sw0_backbone)

    flagged = cnp.check_contamination(prod_dir)
    assert flagged == []


# =============================================================================
# tolerance for an archived/removed --prod-dir
# =============================================================================
def test_main_tolerates_missing_prod_dir_instead_of_exiting(tmp_path, capsys):
    """Archiving a whole production tree (e.g. production_nested_seed2/
    once superseded by _pbn) must not make this script refuse to run --
    it should print a NOTE and still report a clean (all-missing) result
    for every check, not sys.exit."""
    missing_dir = tmp_path / "archived_production_nested_seed2"
    sys.argv = ["check_nested_production.py", "--prod-dir", str(missing_dir)]
    with pytest.raises(SystemExit) as exc_info:
        cnp.main()
    assert exc_info.value.code == 0   # no contamination/byol-subdir mismatches found -> clean exit
    out = capsys.readouterr().out
    assert "NOTE:" in out
    assert "does not exist" in out
    assert "0/" in out   # completion counts all report 0 completed


def test_check_completion_reports_all_missing_for_nonexistent_prod_dir(tmp_path):
    missing_dir = tmp_path / "archived_production_nested_seed2"
    results = cnp.check_completion(missing_dir)
    assert results["heads"]["n_completed"] == 0
    assert len(results["heads"]["missing"]) == results["heads"]["n_expected"]
