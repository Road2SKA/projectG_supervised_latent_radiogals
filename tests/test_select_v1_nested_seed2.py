"""Unit tests for select_v1_nested_seed2.py's v1-restricted selection logic
on synthetic data (no real embeddings/CSV needed for the tie-break tests;
the end-to-end test writes a tiny synthetic lr_encoder_f1_table.csv).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "hyperparameter_sweep"))
import select_v1_nested_seed2 as m  # noqa: E402
import score_nested_seed2 as sm  # noqa: E402


def _select(available, configs):
    best_f1 = max(available.values())
    tied = [name for name, f1 in available.items() if best_f1 - f1 <= m.TIE_TOLERANCE]
    selected = min(tied, key=lambda n: m.tie_break_key_v1(configs[n]))
    return best_f1, tied, selected


def test_all_configs_has_16_v1_entries():
    configs = sm.all_configs()
    v1_configs = {name: cfg for name, cfg in configs.items() if cfg["vic"]}
    assert len(v1_configs) == 16
    assert all(cfg["vic"] for cfg in v1_configs.values())


def test_tie_break_key_v1_has_no_vic_term():
    # Two configs identical except for the (irrelevant, both-True-in-
    # practice) vic field must tie-break identically to each other.
    cfg_a = dict(run_name="a", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant")
    cfg_b = dict(run_name="b", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant")
    key_a = m.tie_break_key_v1(cfg_a)
    key_b = m.tie_break_key_v1(cfg_b)
    assert key_a[:-1] == key_b[:-1]  # only the trailing run_name differs


def test_tie_break_prefers_smaller_projection_dim_first():
    configs = {
        "big":   dict(run_name="big",   pd=512, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant"),
        "small": dict(run_name="small", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant"),
    }
    _, tied, selected = _select({"big": 0.80, "small": 0.80}, configs)
    assert set(tied) == {"big", "small"}
    assert selected == "small"


def test_tie_break_prefers_higher_weight_decay_after_projection_dim():
    configs = {
        "wd_low":  dict(run_name="wd_low",  pd=128, aug="quart_ext", vic=True, wd=0.0001, lr_schedule="constant"),
        "wd_high": dict(run_name="wd_high", pd=128, aug="quart_ext", vic=True, wd=0.001,  lr_schedule="constant"),
    }
    _, _, selected = _select({"wd_low": 0.80, "wd_high": 0.80}, configs)
    assert selected == "wd_high"


def test_tie_break_falls_back_to_alphabetical_run_name():
    configs = {
        "zzz": dict(run_name="zzz", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant"),
        "aaa": dict(run_name="aaa", pd=128, aug="quart_ext", vic=True, wd=0.001, lr_schedule="constant"),
    }
    _, _, selected = _select({"zzz": 0.80, "aaa": 0.80}, configs)
    assert selected == "aaa"


def test_end_to_end_writes_only_v1_selection_files_and_preserves_existing(tmp_path):
    scoring_dir = tmp_path
    # Pre-existing score_nested_seed2.py outputs that must survive untouched.
    old_selection = scoring_dir / "selection_fold0.json"
    old_selection.write_text('{"sentinel": "do-not-touch"}')

    configs = sm.all_configs()
    v0_name = next(n for n, c in configs.items() if not c["vic"])
    v1_names = [n for n, c in configs.items() if c["vic"]]

    header = "run_name,fold_0\n"
    rows = [f"{v0_name},0.99\n"]  # highest overall, but NOT v1 -> must be excluded
    for i, name in enumerate(v1_names):
        rows.append(f"{name},{0.5 + i * 0.001}\n")
    (scoring_dir / "lr_encoder_f1_table.csv").write_text(header + "".join(rows))

    sys.argv = ["select_v1_nested_seed2.py", "--scoring-dir", str(scoring_dir), "--folds", "0"]
    m.main()

    # Old file untouched.
    assert json.loads(old_selection.read_text()) == {"sentinel": "do-not-touch"}

    # New file written, and its selected/best config is one of the 16 v1 configs.
    new_selection = json.loads((scoring_dir / "selection_v1_fold0.json").read_text())
    assert new_selection["n_configs_available"] == 16
    assert new_selection["selected_config"] in v1_names
    assert new_selection["selected_config"] != v0_name
