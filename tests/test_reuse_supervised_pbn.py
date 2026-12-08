"""Tests for scripts/reuse_supervised_pbn.py against a tiny fake
production_nested_seed2/ tree -- never touches the real tree."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reuse_supervised_pbn as rsp  # noqa: E402


def _build_old_tree(tmp_path, tasks_and_fs):
    old_prod = tmp_path / "production_nested_seed2"
    for task, fs in tasks_and_fs.items():
        for f in fs:
            for fold in range(5):
                out_dir = old_prod / task / "Supervised" / f"f{f}" / f"cross_val_{fold}"
                out_dir.mkdir(parents=True)
                (out_dir / "test_metrics.json").write_text(json.dumps({"test_macro_f1": 0.5}))
    return old_prod


def test_dry_run_plans_without_creating_anything(tmp_path):
    old_prod = _build_old_tree(tmp_path, {"fractions": ["0.05", "0.1", "0.25", "0.5", "1"],
                                           "fri_vs_frii": ["1"], "multilabel": ["1"]})
    new_prod = tmp_path / "production_nested_seed2_pbn"

    plan = rsp.plan_copies(old_prod, new_prod, rsp.DEFAULT_TASKS)
    assert len(plan) == 3
    assert not new_prod.exists()
    assert rsp.count_results(old_sup for old_sup, _ in plan) == 35


def test_apply_copies_creates_real_independent_copies_covering_all_results(tmp_path):
    old_prod = _build_old_tree(tmp_path, {"fractions": ["0.05", "0.1", "0.25", "0.5", "1"],
                                           "fri_vs_frii": ["1"], "multilabel": ["1"]})
    new_prod = tmp_path / "production_nested_seed2_pbn"

    plan = rsp.plan_copies(old_prod, new_prod, rsp.DEFAULT_TASKS)
    created = rsp.apply_copies(plan)
    assert len(created) == 3
    for copied_dir in created:
        assert copied_dir.is_dir()
        assert not copied_dir.is_symlink()

    assert rsp.count_results(new_prod / t / "Supervised" for t in rsp.DEFAULT_TASKS) == 35
    # spot-check one file is actually reachable through the new tree.
    metrics_path = new_prod / "fractions" / "Supervised" / "f1" / "cross_val_0" / "test_metrics.json"
    assert json.loads(metrics_path.read_text())["test_macro_f1"] == 0.5

    # independent of the old tree -- deleting the source must not affect the copy.
    shutil.rmtree(old_prod)
    assert json.loads(metrics_path.read_text())["test_macro_f1"] == 0.5


def test_refuses_to_overwrite_existing_target(tmp_path):
    old_prod = _build_old_tree(tmp_path, {"fractions": ["1"], "fri_vs_frii": ["1"], "multilabel": ["1"]})
    new_prod = tmp_path / "production_nested_seed2_pbn"
    (new_prod / "fractions" / "Supervised").mkdir(parents=True)

    with pytest.raises(FileExistsError):
        rsp.plan_copies(old_prod, new_prod, rsp.DEFAULT_TASKS)


def test_errors_clearly_if_old_results_missing(tmp_path):
    old_prod = tmp_path / "production_nested_seed2"  # never populated
    new_prod = tmp_path / "production_nested_seed2_pbn"

    with pytest.raises(FileNotFoundError):
        rsp.plan_copies(old_prod, new_prod, rsp.DEFAULT_TASKS)


def test_main_dry_run_prints_plan_and_creates_nothing(tmp_path, capsys):
    old_prod = _build_old_tree(tmp_path, {"fractions": ["1"], "fri_vs_frii": ["1"], "multilabel": ["1"]})
    new_prod = tmp_path / "production_nested_seed2_pbn"

    sys.argv = ["reuse_supervised_pbn.py", "--old-prod-dir", str(old_prod),
                "--new-prod-dir", str(new_prod), "--dry-run"]
    rsp.main()
    assert not new_prod.exists()
    out = capsys.readouterr().out
    assert "DRY_RUN" in out
    assert "15 result(s)" in out  # 3 tasks x 1 f-value x 5 folds
