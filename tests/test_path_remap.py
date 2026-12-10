"""Tests for src/suplat/utils/path_remap.py -- pure path-string logic,
no filesystem access."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from suplat.utils.path_remap import remap_legacy_outputs_path  # noqa: E402


def test_byol_runs_nested_v1_remapped_to_final_byol():
    old = "/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/byol_runs_nested_v1/byol_runs/pd128_x_sw0.5_f1_labelfix/data_seed_2/training_seed_2/cross_val_4"
    new = remap_legacy_outputs_path(old)
    assert new == "/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/final_byol/byol_runs/pd128_x_sw0.5_f1_labelfix/data_seed_2/training_seed_2/cross_val_4"


def test_hyperparameter_tuning_nested_seed2_remapped_to_grid_byol():
    old = "outputs/hyperparameter_tuning_nested_seed2/scoring/selection_fold0.json"
    assert remap_legacy_outputs_path(old) == "outputs/grid_byol/scoring/selection_fold0.json"


def test_production_nested_seed2_pbn_remapped_to_final_classifiers():
    old = "outputs/production_nested_seed2_pbn/wsup/Linear_encoder/sw0.1_f1/cross_val_0"
    assert remap_legacy_outputs_path(old) == "outputs/final_classifiers/wsup/Linear_encoder/sw0.1_f1/cross_val_0"


def test_grids_nested_seed2_pbn_remapped_before_grids_nested_seed2_plain():
    """grids_nested_seed2_pbn and grids_nested_seed2 are distinct exact
    path components -- the _pbn one must map to grid_classifiers/selection,
    never collapse onto the plain one's grid_classifiers target."""
    old_pbn = "outputs/grids_nested_seed2_pbn/selection_Linear_encoder_fold0.json"
    old_plain = "outputs/grids_nested_seed2/heads/sw0.1_f1/cross_val_0"
    assert remap_legacy_outputs_path(old_pbn) == "outputs/grid_classifiers/selection/selection_Linear_encoder_fold0.json"
    assert remap_legacy_outputs_path(old_plain) == "outputs/grid_classifiers/heads/sw0.1_f1/cross_val_0"


def test_no_op_when_no_legacy_name_present():
    p = "outputs/final_byol/byol_runs/pd128_x_sw0.1_f1/data_seed_2/training_seed_2/cross_val_1"
    assert remap_legacy_outputs_path(p) == p


def test_no_op_when_legacy_name_not_directly_under_outputs():
    """A directory that happens to share a legacy name, but isn't a child
    of an `outputs` directory, must NOT be rewritten (avoids false
    positives on unrelated paths)."""
    p = "/some/other/project/byol_runs_nested_v1/foo"
    assert remap_legacy_outputs_path(p) == p


def test_preserves_input_type_path_vs_str():
    old_str = "outputs/byol_runs_nested_v1/foo"
    assert isinstance(remap_legacy_outputs_path(old_str), str)
    old_path = Path(old_str)
    result = remap_legacy_outputs_path(old_path)
    assert isinstance(result, Path)
    assert result == Path("outputs/final_byol/foo")
