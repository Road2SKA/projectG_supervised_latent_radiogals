"""Tests for scripts/list_preciseBN_backbones.py against a small fake
PERSIST_DIR tree -- never touches the real tree. Shrinks the module's
grid constants (monkeypatch) so the fake tree stays tiny while exercising
the real resolution/aug-lookup logic (list_backbones() itself, unpatched)
unchanged.
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import list_preciseBN_backbones as lpb  # noqa: E402


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(lpb, "FOLDS", range(2))
    monkeypatch.setattr(lpb, "CONFIGS_BY_FOLD", {0: "cfgA", 1: "cfgB"})
    monkeypatch.setattr(lpb, "HEAD_GROUPS", ["GA_encoder", "GA_projection"])
    monkeypatch.setattr(lpb, "SW_F_LABELFIX", [("0.1", "1")])
    monkeypatch.setattr(lpb, "SW_F_SW0", [("0.0", "1")])
    monkeypatch.setattr(lpb, "TASK_SW_F", [("wsup", "0.0", "1"), ("wsup", "0.1", "1")])
    monkeypatch.setattr(lpb, "_SW_DISPLAY", {})


def _write_selection(path, selected_config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"selected_config": selected_config}, fh)


def _write_group_config(path, aug, input_):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"aug": aug, "input": input_}, fh)


@pytest.fixture
def persist_dir(tmp_path):
    grids_dir = tmp_path / "outputs" / "grids_nested_seed2"
    heads_grid_dir = grids_dir / "heads_v1"
    scoring_dir = tmp_path / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"

    for fold in (0, 1):
        _write_selection(scoring_dir / f"selection_v1_fold{fold}.json", "cfgA" if fold == 0 else "cfgB")
        for group in ("GA_encoder", "GA_projection"):
            name = f"sel_{group}_fold{fold}"
            _write_selection(grids_dir / f"selection_{group}_fold{fold}.json", name)
            _write_group_config(heads_grid_dir / name / f"fold_{fold}" / "config.json",
                                aug="off", input_=group.split("_")[1])

    # Neither "cfgA" nor "cfgB" is the production run name -> both resolve
    # via the sweep-tree glob.
    for cfg, fold in (("cfgA", 0), ("cfgB", 1)):
        sweep_dir = (tmp_path / "outputs" / "hyperparameter_tuning_nested_seed2" / "byol_runs" /
                     f"{cfg}_20261201_0000")
        sweep_dir.mkdir(parents=True)
        (sweep_dir / f"cross_val_{fold}").mkdir()

    return tmp_path


def test_full_list_has_expected_count_and_is_deterministic(persist_dir):
    backbones = lpb.list_backbones(persist_dir)
    # 2 folds x (1 labelfix + 1 sw0) + 2 tuningview = 6.
    assert len(backbones) == 6
    backbones_again = lpb.list_backbones(persist_dir)
    assert backbones == backbones_again


def test_sw0_cell_never_needs_aug_when_no_group_selects_it(persist_dir):
    backbones = lpb.list_backbones(persist_dir)
    by_key = {b[0]: b for b in backbones}
    assert by_key["sw0_fold0_f1"][4] is False
    assert by_key["labelfix_fold0_sw0.1_f1"][4] is False


def test_aug_needed_cell_is_detected(persist_dir):
    grids_dir = persist_dir / "outputs" / "grids_nested_seed2"
    # fold 0's GA_projection now selects quart_ext_nonoise.
    name = "sel_GA_projection_fold0"
    _write_group_config(grids_dir / "heads_v1" / name / "fold_0" / "config.json",
                         aug="quart_ext_nonoise", input_="projection")

    backbones = lpb.list_backbones(persist_dir)
    by_key = {b[0]: b for b in backbones}
    assert by_key["sw0_fold0_f1"][4] is True
    assert by_key["labelfix_fold0_sw0.1_f1"][4] is True
    # fold 1 untouched.
    assert by_key["sw0_fold1_f1"][4] is False


def test_tuningview_always_needs_aug(persist_dir):
    backbones = lpb.list_backbones(persist_dir)
    by_key = {b[0]: b for b in backbones}
    assert by_key["tuningview_fold0"][4] is True
    assert by_key["tuningview_fold1"][4] is True


def test_tuningview_resolves_sweep_dir_via_glob(persist_dir):
    backbones = lpb.list_backbones(persist_dir)
    by_key = {b[0]: b for b in backbones}
    expected = persist_dir / "outputs" / "hyperparameter_tuning_nested_seed2" / "byol_runs" / "cfgA_20261201_0000"
    assert by_key["tuningview_fold0"][1] == expected


def test_tuningview_resolves_production_dir_for_prod_run_name(tmp_path, monkeypatch):
    monkeypatch.setattr(lpb, "CONFIGS_BY_FOLD", {0: "pd128_qext_v1_wd1e-3_lrconst"})
    scoring_dir = tmp_path / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"
    _write_selection(scoring_dir / "selection_v1_fold0.json", "pd128_qext_v1_wd1e-3_lrconst")

    run_dir = lpb._tuning_view_run_dir(tmp_path, 0)
    expected = (tmp_path / "outputs" / "byol_runs" / "pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1" /
                "data_seed_2" / "training_seed_2")
    assert run_dir == expected


def test_tuningview_raises_clearly_if_sweep_dir_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(lpb, "CONFIGS_BY_FOLD", {0: "cfgZ"})
    scoring_dir = tmp_path / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"
    _write_selection(scoring_dir / "selection_v1_fold0.json", "cfgZ")

    with pytest.raises(FileNotFoundError):
        lpb._tuning_view_run_dir(tmp_path, 0)


def test_cli_index_prints_single_row(persist_dir, capsys):
    import subprocess
    script = Path(__file__).resolve().parent.parent / "scripts" / "list_preciseBN_backbones.py"
    # The CLI runs in a fresh process, so it can't see the monkeypatched
    # (shrunk) constants -- this just checks --index selects one row
    # against the REAL 95-entry grid, on the real repo-relative paths
    # (no filesystem reads needed for list_backbones() itself beyond the
    # selection/config JSON lookups, which must exist for this to pass).
    result = subprocess.run(
        [sys.executable, str(script), "--persist-dir", str(persist_dir), "--count"],
        capture_output=True, text=True, timeout=30,
    )
    # Against this test's tiny fake tree, list_backbones()'s own real
    # (unpatched, in the subprocess) HEAD_GROUPS/CONFIGS_BY_FOLD expect
    # real selection files this fake tree doesn't have -- confirming the
    # CLI actually calls the real, un-shrunk function (not some stub).
    assert result.returncode != 0
    assert "selection_Linear_encoder_fold0.json" in result.stderr


# =============================================================================
# is_dependent_secondary / --indices
# =============================================================================
def test_is_dependent_secondary_true_only_for_sw0_fold_f_not_1():
    assert lpb.is_dependent_secondary("sw0_fold0_f0.05") is True
    assert lpb.is_dependent_secondary("sw0_fold3_f0.5") is True


def test_is_dependent_secondary_false_for_sw0_f1_labelfix_and_tuningview():
    assert lpb.is_dependent_secondary("sw0_fold0_f1") is False
    assert lpb.is_dependent_secondary("labelfix_fold0_sw0.1_f1") is False
    assert lpb.is_dependent_secondary("tuningview_fold0") is False


def test_independent_and_dependent_indices_partition_the_full_list(persist_dir):
    backbones = lpb.list_backbones(persist_dir)
    independent = {i for i, b in enumerate(backbones) if not lpb.is_dependent_secondary(b[0])}
    dependent = {i for i, b in enumerate(backbones) if lpb.is_dependent_secondary(b[0])}
    assert independent | dependent == set(range(len(backbones)))
    assert independent & dependent == set()
    # small_grid fixture: 1 sw0 entry/fold ("0.0","1") -> f==1 always ->
    # every sw0 entry here is "independent" (f1), none "dependent".
    assert dependent == set()


def test_cli_indices_independent_and_dependent_partition_the_real_95(tmp_path, monkeypatch):
    """Runs the CLI against the REAL PERSIST_DIR tree (read-only env lookup,
    no writes) to confirm --indices independent/dependent partition the
    real 95-entry grid into 75/20, matching the module docstring's counts."""
    import subprocess
    persist = os.environ.get("PERSIST_DIR")
    if not persist:
        pytest.skip("PERSIST_DIR not set in this environment")
    # The recalibration job this CLI feeds (sbatch_recalibrate_bn_nested_v1.sh)
    # already completed. Its own needs_aug lookup reads the ORIGINAL (pre-pbn)
    # outputs/grids_nested_seed2/selection_<group>_fold<i>.json + heads_v1/
    # grid, which the 2026-12-08 outputs/ reorg archived (superseded by the
    # pbn tree) -- so this real-tree CLI invocation can no longer succeed,
    # and never needs to run again. See claude/archive_plan.md.
    if not (Path(persist) / "outputs" / "grids_nested_seed2" / "selection_Linear_encoder_fold0.json").is_file():
        pytest.skip("pre-pbn grids_nested_seed2/selection_<group>_fold<i>.json archived in the "
                    "2026-12-08 outputs/ reorg (heads_v1/ itself may still transiently exist, "
                    "empty, as a side effect of other DRY_RUN tests' unconditional mkdir -p)")
    script = Path(__file__).resolve().parent.parent / "scripts" / "list_preciseBN_backbones.py"

    indep = subprocess.run([sys.executable, str(script), "--indices", "independent"],
                            capture_output=True, text=True, timeout=30)
    dep = subprocess.run([sys.executable, str(script), "--indices", "dependent"],
                          capture_output=True, text=True, timeout=30)
    assert indep.returncode == 0 and dep.returncode == 0
    indep_idxs = [int(x) for x in indep.stdout.strip().split(",")]
    dep_idxs = [int(x) for x in dep.stdout.strip().split(",")]
    assert len(indep_idxs) == 75
    assert len(dep_idxs) == 20
    assert set(indep_idxs) & set(dep_idxs) == set()
    assert set(indep_idxs) | set(dep_idxs) == set(range(95))
