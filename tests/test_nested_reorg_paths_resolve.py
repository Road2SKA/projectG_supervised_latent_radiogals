"""Guards the outputs/ reorg: the 2026-12-08 consolidation into
grid_byol/grid_classifiers/final_byol/final_classifiers, and the
2026-12-09 cleanup that removed the 5 backward-compat symlinks those new
trees left behind (hyperparameter_tuning_nested_seed2, grids_nested_seed2,
grids_nested_seed2_pbn, byol_runs_nested_v1, production_nested_seed2_pbn --
see claude/archive_plan.md and claude/handover-nested-cv.md). Every live
reference to the 5 old names was repointed to the new ones first (grep
over scripts/, jobs/ excl. _archive/, src/, notebooks/, tests/, CLAUDE.md
came back clean) before the symlinks were removed, so this file now
asserts the NEW names are real directories and the OLD names are gone --
not, as before 2026-12-09, that the old names still resolve.

Static filesystem checks only, no dependency on any particular file
existing inside.
"""
from pathlib import Path

import pytest

PERSIST_DIR = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
OUTPUTS = PERSIST_DIR / "outputs"

REMOVED_OLD_TOP_LEVEL_NAMES = [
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


@pytest.fixture(autouse=True)
def skip_if_no_persist_dir():
    if not OUTPUTS.is_dir():
        pytest.skip(f"{OUTPUTS} not reachable in this environment")


@pytest.mark.parametrize("name", NEW_TOP_LEVEL_NAMES)
def test_new_top_level_tree_is_a_real_directory(name):
    p = OUTPUTS / name
    assert p.is_dir(), f"{p} should be a real (non-symlink) directory"
    assert not p.is_symlink(), f"{p} should be the real tree, not itself a symlink"


@pytest.mark.parametrize("name", REMOVED_OLD_TOP_LEVEL_NAMES)
def test_old_top_level_name_no_longer_exists(name):
    """The 2026-12-08 reorg left these as symlinks for backward
    compatibility; the 2026-12-09 cleanup removed them once every live
    reference was repointed (see module docstring). A dangling symlink
    would still be "not is_dir()"/"not is_file()" but would fail
    exists()==False with follow_symlinks, so check lexists() explicitly
    to also catch a symlink accidentally left behind pointing nowhere."""
    p = OUTPUTS / name
    assert not p.exists(), f"{p} should have been removed by the 2026-12-09 cleanup"
    assert not p.is_symlink(), f"{p} should not even exist as a (possibly dangling) symlink"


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
