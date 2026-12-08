"""Guards the 2026-12-08 outputs/ reorg (claude/archive_plan.md): every old
top-level name that got consolidated into a new tree must still resolve, as
a symlink, to a real directory -- so anything with a recorded path pointing
at the old name (config.json run_dir fields, habit, old notebook cells not
yet re-run) doesn't silently hit a dangling reference.

Static filesystem checks only (symlink + resolve), no dependency on any
particular file existing inside.
"""
from pathlib import Path

import pytest

PERSIST_DIR = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
OUTPUTS = PERSIST_DIR / "outputs"

OLD_TOP_LEVEL_NAMES = [
    "hyperparameter_tuning_nested_seed2",
    "grids_nested_seed2",
    "grids_nested_seed2_pbn",
    "byol_runs_nested_v1",
    "production_nested_seed2_pbn",
]

NEW_TOP_LEVEL_NAMES = [
    "grid_byol",
    "grid_classifiers",
    "final_byol",
    "final_classifiers",
]

# grid_classifiers renamed heads_v1_pbn->heads and knn_rf_v1_pbn->knn_rf --
# per the user's explicit "top-level symlinks are enough" decision
# (claude/archive_plan.md decision 3), there is NO inner alias for these;
# the old grids_nested_seed2/heads_v1_pbn sub-path does NOT resolve, only
# the top-level grids_nested_seed2 name itself does. Nothing to test here
# beyond the top-level symlink checks above.


@pytest.fixture(autouse=True)
def skip_if_no_persist_dir():
    if not OUTPUTS.is_dir():
        pytest.skip(f"{OUTPUTS} not reachable in this environment")


@pytest.mark.parametrize("name", NEW_TOP_LEVEL_NAMES)
def test_new_top_level_tree_is_a_real_directory(name):
    p = OUTPUTS / name
    assert p.is_dir(), f"{p} should be a real (non-symlink) directory"
    assert not p.is_symlink(), f"{p} should be the real tree, not itself a symlink"


@pytest.mark.parametrize("name", OLD_TOP_LEVEL_NAMES)
def test_old_top_level_name_is_a_symlink_resolving_to_a_real_directory(name):
    p = OUTPUTS / name
    assert p.is_symlink(), f"{p} should be a symlink left behind by the reorg"
    assert p.resolve().is_dir(), f"{p} -> {p.resolve()} does not resolve to a real directory"


def test_grids_nested_seed2_pbn_resolves_under_grid_classifiers_selection():
    p = OUTPUTS / "grids_nested_seed2_pbn"
    assert p.resolve() == (OUTPUTS / "grid_classifiers" / "selection").resolve()


def test_byol_runs_nested_v1_resolves_to_final_byol():
    p = OUTPUTS / "byol_runs_nested_v1"
    assert p.resolve() == (OUTPUTS / "final_byol").resolve()


def test_production_nested_seed2_pbn_resolves_to_final_classifiers():
    p = OUTPUTS / "production_nested_seed2_pbn"
    assert p.resolve() == (OUTPUTS / "final_classifiers").resolve()


def test_hyperparameter_tuning_nested_seed2_resolves_to_grid_byol():
    p = OUTPUTS / "hyperparameter_tuning_nested_seed2"
    assert p.resolve() == (OUTPUTS / "grid_byol").resolve()


def test_grids_nested_seed2_resolves_to_grid_classifiers():
    p = OUTPUTS / "grids_nested_seed2"
    assert p.resolve() == (OUTPUTS / "grid_classifiers").resolve()


@pytest.mark.parametrize("subdir", ["tuningview", "selection"])
def test_grid_byol_has_expected_subdirs(subdir):
    assert (OUTPUTS / "grid_byol" / subdir).is_dir()


@pytest.mark.parametrize("subdir", ["heads", "knn_rf", "supervised", "selection"])
def test_grid_classifiers_has_expected_subdirs(subdir):
    assert (OUTPUTS / "grid_classifiers" / subdir).is_dir()


@pytest.mark.parametrize("fold", range(5))
def test_grid_byol_tuningview_has_all_5_fold_backbones(fold):
    fold_dir = OUTPUTS / "grid_byol" / "tuningview" / f"fold{fold}"
    assert fold_dir.is_dir()
    assert (fold_dir / "byol_model_best.pt").is_file()
    assert (fold_dir / "byol_model_best_preciseBN.pt").is_file()
    assert (fold_dir / "data" / "byol").is_dir()
    assert (fold_dir / "data" / "byol_preciseBN").is_dir()


