"""Unit tests for score_nested_seed2.py's selection/tie-break logic on
synthetic data (no real embeddings/splits needed).

score_nested_seed2.py has no top-level argparse/data-loading side effects
(args = parse_args() only runs inside main(), guarded by
`if __name__ == "__main__":`), so it's safe to import directly.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "hyperparameter_sweep"))
import score_nested_seed2 as m  # noqa: E402


def _select(available, configs):
    """Mirrors the selection block in main(): best/tied/selected."""
    best_f1 = max(available.values())
    tied = [name for name, f1 in available.items() if best_f1 - f1 <= m.TIE_TOLERANCE]
    selected = min(tied, key=lambda n: m.tie_break_key(configs[n]))
    return best_f1, tied, selected


def test_tie_tolerance_is_0_01_matching_summarise_grid_seed1():
    assert m.TIE_TOLERANCE == 0.01


def test_all_configs_has_32_distinct_entries():
    configs = m.all_configs()
    assert len(configs) == 32
    assert len(set(configs)) == 32


def test_within_tolerance_counts_as_tied_outside_does_not():
    configs = {
        "a": dict(run_name="a", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
        "b": dict(run_name="b", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
        "c": dict(run_name="c", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
    }
    # Deliberately not testing exactly-at-the-boundary (best_f1 - TOLERANCE):
    # that lands on an unstable float (0.70 - 0.01 != 0.69 bit-for-bit), which
    # would make this test a coin-flip on float rounding rather than a check
    # of the <= TIE_TOLERANCE rule itself. "b" and "c" sit clearly inside/
    # outside instead.
    best_f1 = 0.70
    available = {
        "a": best_f1,
        "b": best_f1 - m.TIE_TOLERANCE / 2,       # clearly inside -> tied
        "c": best_f1 - m.TIE_TOLERANCE - 0.005,   # clearly outside -> not tied
    }
    best, tied, selected = _select(available, configs)
    assert best == best_f1
    assert set(tied) == {"a", "b"}
    assert "c" not in tied


def test_single_available_config_is_trivially_best_tied_selected():
    configs = {"only": dict(run_name="only", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant")}
    best, tied, selected = _select({"only": 0.5}, configs)
    assert best == 0.5
    assert tied == ["only"]
    assert selected == "only"


def test_tie_break_prefers_smaller_projection_dim_first():
    configs = {
        "big":   dict(run_name="big",   pd=512, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
        "small": dict(run_name="small", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
    }
    available = {"big": 0.80, "small": 0.80}
    _, tied, selected = _select(available, configs)
    assert set(tied) == {"big", "small"}
    assert selected == "small"


def test_tie_break_prefers_vicreg_off_after_projection_dim():
    configs = {
        "vic_on":  dict(run_name="vic_on",  pd=128, aug="quart_ext", vic=True,  wd=0.001, lr_schedule="constant"),
        "vic_off": dict(run_name="vic_off", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
    }
    _, _, selected = _select({"vic_on": 0.80, "vic_off": 0.80}, configs)
    assert selected == "vic_off"


def test_tie_break_prefers_higher_weight_decay_after_vicreg():
    configs = {
        "wd_low":  dict(run_name="wd_low",  pd=128, aug="quart_ext", vic=False, wd=0.0001, lr_schedule="constant"),
        "wd_high": dict(run_name="wd_high", pd=128, aug="quart_ext", vic=False, wd=0.001,  lr_schedule="constant"),
    }
    _, _, selected = _select({"wd_low": 0.80, "wd_high": 0.80}, configs)
    assert selected == "wd_high"


def test_tie_break_prefers_constant_lr_schedule_after_weight_decay():
    configs = {
        "step":     dict(run_name="step",     pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="step"),
        "constant": dict(run_name="constant", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
    }
    _, _, selected = _select({"step": 0.80, "constant": 0.80}, configs)
    assert selected == "constant"


def test_tie_break_falls_back_to_alphabetical_run_name():
    configs = {
        "zzz": dict(run_name="zzz", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
        "aaa": dict(run_name="aaa", pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant"),
    }
    _, _, selected = _select({"zzz": 0.80, "aaa": 0.80}, configs)
    assert selected == "aaa"


@pytest.mark.parametrize("production_f1,others,expect_best,expect_tied,expect_selected", [
    # production is strictly best and alone -> best/tied/selected all True
    (0.90, {"other": 0.5}, True, True, True),
    # production ties for best with a strictly-preferred-on-tiebreak config:
    # "is_best" only means "achieves the max value", which a tie still does
    # -> best/tied True, but not the one picked by the tie-break
    (0.80, {"other": 0.80}, True, True, False),
    # production is well below best -> none of the three
    (0.10, {"other": 0.90}, False, False, False),
])
def test_production_flags(production_f1, others, expect_best, expect_tied, expect_selected):
    configs = {m.REUSED_RUN_NAME: dict(run_name=m.REUSED_RUN_NAME, pd=128, aug="quart_ext",
                                        vic=True, wd=0.001, lr_schedule="constant")}
    for name in others:
        # deliberately preferred on every tie-break axis over the production config
        configs[name] = dict(run_name=name, pd=128, aug="quart_ext", vic=False, wd=0.001, lr_schedule="constant")

    available = {m.REUSED_RUN_NAME: production_f1, **others}
    best_f1, tied, selected = _select(available, configs)

    is_best = available[m.REUSED_RUN_NAME] == best_f1
    is_tied = m.REUSED_RUN_NAME in tied
    is_selected = selected == m.REUSED_RUN_NAME

    assert is_best == expect_best
    assert is_tied == expect_tied
    assert is_selected == expect_selected
