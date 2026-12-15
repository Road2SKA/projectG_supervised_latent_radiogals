"""Unit tests for select_v1_nested_seed2.py's v1-restricted selection logic
on synthetic data (no real embeddings/CSV needed for the tie-break tests;
the end-to-end test writes a tiny synthetic lr_encoder_f1_table.csv).
"""
import json
import sys
from pathlib import Path

import pytest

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


def test_main_exits_nonzero_when_a_requested_fold_has_no_v1_configs(tmp_path):
    """outputs/logs/inductive/04_stage3_bugfix.md: a requested fold with
    zero scored v1 configs available (e.g. upstream score_nested_seed2.py
    silently [SKIP]ped everything due to the resolve_run_dir bug) must make
    main() exit non-zero, not print a [WARN] and exit 0 -- downstream
    stages 5/8 need selection_v1_fold<i>.json to exist, and would
    otherwise fail on a confusing missing-file error with no indication
    the REAL failure happened here."""
    scoring_dir = tmp_path
    (scoring_dir / "lr_encoder_f1_table.csv").write_text("run_name,fold_0\n")  # header only, zero rows

    sys.argv = ["select_v1_nested_seed2.py", "--scoring-dir", str(scoring_dir), "--folds", "0"]
    with pytest.raises(SystemExit) as exc_info:
        m.main()
    assert exc_info.value.code != 0
    assert not (scoring_dir / "selection_v1_fold0.json").exists()


def test_main_still_writes_selection_files_for_folds_that_do_have_data(tmp_path):
    """A mix of one good fold and one empty fold: the good fold's
    selection_v1_fold<i>.json must still be written (failing loudly is
    about the exit code, not suppressing the work that DID succeed), and
    main() must still exit non-zero overall."""
    scoring_dir = tmp_path
    configs = sm.all_configs()
    v1_names = [n for n, c in configs.items() if c["vic"]]

    header = "run_name,fold_0,fold_1\n"
    rows = [f"{name},{0.5 + i * 0.001},\n" for i, name in enumerate(v1_names)]  # fold_1 empty for everyone
    (scoring_dir / "lr_encoder_f1_table.csv").write_text(header + "".join(rows))

    sys.argv = ["select_v1_nested_seed2.py", "--scoring-dir", str(scoring_dir), "--folds", "0", "1"]
    with pytest.raises(SystemExit) as exc_info:
        m.main()
    assert exc_info.value.code != 0
    assert (scoring_dir / "selection_v1_fold0.json").exists()
    assert not (scoring_dir / "selection_v1_fold1.json").exists()
