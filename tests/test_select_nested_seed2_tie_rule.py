"""Unit tests for scripts/select_nested_seed2.py's selection/tie-break logic
on synthetic data (no real grid directories needed).

select_nested_seed2.py has no top-level argparse/data-loading side effects
(args = parse_args() only runs inside main(), guarded by
`if __name__ == "__main__":`), so it's safe to import directly.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import select_nested_seed2 as m  # noqa: E402


def _rows(f1_by_name, aug_by_name=None, wd_by_name=None, batch_by_name=None, scheduler_by_name=None):
    aug_by_name = aug_by_name or {}
    wd_by_name = wd_by_name or {}
    batch_by_name = batch_by_name or {}
    scheduler_by_name = scheduler_by_name or {}
    return [
        (name, dict(
            aug=aug_by_name.get(name, "off"), wd=wd_by_name.get(name, 0.0),
            batch_size=batch_by_name.get(name, "256"), scheduler=scheduler_by_name.get(name, "none"),
        ), f1)
        for name, f1 in f1_by_name.items()
    ]


def test_tie_tolerance_is_0_01_matching_summarise_grid_seed1():
    assert m.TIE_TOLERANCE == 0.01


def test_within_tolerance_counts_as_tied_outside_does_not():
    rows = _rows({"a": 0.70, "b": 0.70 - m.TIE_TOLERANCE / 2, "c": 0.70 - m.TIE_TOLERANCE - 0.005})
    params = {"a": 10, "b": 10, "c": 10}
    best_f1, tied, selected = m.select(rows, params)
    assert best_f1 == 0.70
    assert set(tied) == {"a", "b"}
    assert "c" not in tied


def test_single_available_config_is_trivially_best_tied_selected():
    rows = _rows({"only": 0.5})
    best_f1, tied, selected = m.select(rows, {"only": 10})
    assert best_f1 == 0.5
    assert tied == ["only"]
    assert selected == "only"


def test_tie_break_prefers_fewest_trainable_params_first():
    rows = _rows({"big": 0.80, "small": 0.80})
    _, tied, selected = m.select(rows, {"big": 1000, "small": 10})
    assert set(tied) == {"big", "small"}
    assert selected == "small"


def test_tie_break_prefers_aug_off_after_params():
    rows = _rows({"with_aug": 0.80, "no_aug": 0.80}, aug_by_name={"with_aug": "quart_ext_nonoise", "no_aug": "off"})
    _, _, selected = m.select(rows, {"with_aug": 10, "no_aug": 10})
    assert selected == "no_aug"


def test_tie_break_prefers_higher_weight_decay_after_aug():
    rows = _rows({"wd_low": 0.80, "wd_high": 0.80}, wd_by_name={"wd_low": 0.0001, "wd_high": 0.1})
    _, _, selected = m.select(rows, {"wd_low": 10, "wd_high": 10})
    assert selected == "wd_high"


def test_tie_break_prefers_batch_256_after_weight_decay():
    rows = _rows({"b64": 0.80, "b256": 0.80}, batch_by_name={"b64": "64", "b256": "256"})
    _, _, selected = m.select(rows, {"b64": 10, "b256": 10})
    assert selected == "b256"


def test_tie_break_prefers_scheduler_none_after_batch_size():
    rows = _rows({"plateau": 0.80, "none": 0.80},
                 scheduler_by_name={"plateau": "plateau", "none": "none"})
    _, _, selected = m.select(rows, {"plateau": 10, "none": 10})
    assert selected == "none"


def test_tie_break_key_has_5_levels_matching_select_for_group_v2():
    key = m.tie_break_key(trainable_params=10, aug="off", wd=0.001, batch=256, scheduler="none")
    assert len(key) == 5


def test_expected_names_supervised_has_72_distinct_entries():
    names = m.expected_names_supervised()
    assert len(names) == 72
    assert len(set(names)) == 72


def test_expected_names_heads_has_72_distinct_entries_per_group():
    for htag in m.HIDDEN_TAGS:
        for inp in m.INPUTS:
            names = m.expected_names_heads(htag, inp)
            assert len(names) == 72
            assert len(set(names)) == 72


def test_group_order_has_supervised_plus_6_head_groups_plus_4_knn_rf_groups():
    assert m.GROUP_ORDER[0] == "Supervised"
    assert len(m.GROUP_ORDER) == 11
    assert set(m.GROUP_ORDER[1:]) == {
        "Linear_encoder", "Linear_projection",
        "MLP1_encoder", "MLP1_projection",
        "MLP2_encoder", "MLP2_projection",
        "KNN_encoder", "KNN_projection",
        "RF_encoder", "RF_projection",
    }


def test_expected_names_knn_has_8_distinct_entries_per_input():
    for inp in m.INPUTS:
        names = m.expected_names_knn(inp)
        assert len(names) == 8
        assert len(set(names)) == 8


def test_expected_names_rf_has_8_distinct_entries_per_input():
    for inp in m.INPUTS:
        names = m.expected_names_rf(inp)
        assert len(names) == 8
        assert len(set(names)) == 8


def test_expected_names_for_group_dispatches_knn_rf_groups():
    assert m.expected_names_for_group("KNN_encoder") == m.expected_names_knn("encoder")
    assert m.expected_names_for_group("KNN_projection") == m.expected_names_knn("projection")
    assert m.expected_names_for_group("RF_encoder") == m.expected_names_rf("encoder")
    assert m.expected_names_for_group("RF_projection") == m.expected_names_rf("projection")


def test_trainable_params_for_knn_rf_is_always_zero():
    assert m.trainable_params_for("KNN_encoder", {}) == 0
    assert m.trainable_params_for("RF_projection", {}) == 0


def test_grid_dir_for_group_routes_knn_rf_to_their_own_dir():
    sup, heads, knn_rf = Path("sup"), Path("heads"), Path("knn_rf")
    assert m.grid_dir_for_group("KNN_encoder", sup, heads, knn_rf) == knn_rf
    assert m.grid_dir_for_group("RF_projection", sup, heads, knn_rf) == knn_rf
    assert m.grid_dir_for_group("Linear_encoder", sup, heads, knn_rf) == heads
    assert m.grid_dir_for_group("Supervised", sup, heads, knn_rf) == sup
