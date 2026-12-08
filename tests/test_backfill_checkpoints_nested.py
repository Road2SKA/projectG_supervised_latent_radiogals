"""Tests for scripts/backfill_checkpoints_nested.py against a tiny fake
production_nested_seed2_pbn/-shaped tree. _run_backfill()/_verify_and_commit()
are monkeypatched to spy on their arguments rather than actually invoking
train_head.py/train_supervised.py as a subprocess -- this test suite
checks ORCHESTRATION (path resolution, arg construction, skip conditions,
--byol-subdir-name passthrough), not the training/verification logic
itself (which is copied verbatim from backfill_checkpoints_v2.py, already
exercised informally there).
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import backfill_checkpoints_nested as bcn  # noqa: E402


def test_labelfix_suffix():
    assert bcn.labelfix_suffix(0.0) == ""
    assert bcn.labelfix_suffix(0.1) == "_labelfix"
    assert bcn.labelfix_suffix(10.0) == "_labelfix"


def test_resolve_head_dir_group_tag_and_labelfix(tmp_path):
    d = bcn.resolve_head_dir(tmp_path, "mlp256", 0.1, 2)
    assert d == tmp_path / "wsup" / "MLP1_encoder" / "sw0.1_f1_labelfix" / "cross_val_2"

    d0 = bcn.resolve_head_dir(tmp_path, "linear", 0.0, 0)
    assert d0 == tmp_path / "wsup" / "Linear_encoder" / "sw0.0_f1" / "cross_val_0"


def test_supervised_dir(tmp_path):
    d = bcn.supervised_dir(tmp_path, 3)
    assert d == tmp_path / "fractions" / "Supervised" / "f1" / "cross_val_3"


def _write_config(run_dir, **extra):
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"run_dir": "/fake/backbone", "splits_dir": "/fake/splits",
           "label_set": "initial_pure", "f": 1.0, "input": "encoder", "hidden": "",
           "aug": "off", "lr": 0.001, "wd": 0.0, "seed": 1, "batch_size": 64,
           "scheduler": "none"}
    cfg.update(extra)
    with open(run_dir / "config.json", "w") as fh:
        json.dump(cfg, fh)
    return cfg


def test_backfill_head_skips_cleanly_when_no_config(tmp_path, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(bcn, "_run_backfill", lambda *a, **k: called.append(a))
    bcn.backfill_head(tmp_path, tmp_path / "tmp", tmp_path, "linear", 0.1, 0, "byol_preciseBN", force=False)
    assert called == []
    assert "no run found" in capsys.readouterr().out


def test_backfill_head_skips_when_model_pt_exists_without_force(tmp_path, monkeypatch, capsys):
    orig_dir = bcn.resolve_head_dir(tmp_path, "linear", 0.1, 0)
    _write_config(orig_dir)
    (orig_dir / "model.pt").touch()

    called = []
    monkeypatch.setattr(bcn, "_run_backfill", lambda *a, **k: called.append(a))
    bcn.backfill_head(tmp_path, tmp_path / "tmp", tmp_path, "linear", 0.1, 0, "byol_preciseBN", force=False)
    assert called == []
    assert "already has model.pt" in capsys.readouterr().out


def test_backfill_head_force_runs_even_if_model_pt_exists(tmp_path, monkeypatch):
    orig_dir = bcn.resolve_head_dir(tmp_path, "linear", 0.1, 0)
    _write_config(orig_dir, byol_subdir_name="byol_preciseBN")
    (orig_dir / "model.pt").touch()

    calls = []
    monkeypatch.setattr(bcn, "_run_backfill", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(bcn, "_verify_and_commit", lambda *a, **k: calls.append("verified"))
    bcn.backfill_head(tmp_path, tmp_path / "tmp", tmp_path, "linear", 0.1, 0, "byol_preciseBN", force=True)
    assert len(calls) == 2


def test_backfill_head_passes_byol_subdir_from_config_json(tmp_path, monkeypatch):
    orig_dir = bcn.resolve_head_dir(tmp_path, "mlp256", 0.0, 1)
    _write_config(orig_dir, byol_subdir_name="byol_preciseBN")

    captured = {}

    def fake_run_backfill(run_dir, script, extra_args, tmp_out_dir, persist_dir):
        captured["extra_args"] = extra_args

    monkeypatch.setattr(bcn, "_run_backfill", fake_run_backfill)
    monkeypatch.setattr(bcn, "_verify_and_commit", lambda *a, **k: None)
    bcn.backfill_head(tmp_path, tmp_path / "tmp", tmp_path, "mlp256", 0.0, 1, "byol_preciseBN", force=False)

    args = captured["extra_args"]
    idx = args.index("--byol-subdir-name")
    assert args[idx + 1] == "byol_preciseBN"


def test_backfill_head_falls_back_to_cli_default_when_config_missing_field(tmp_path, monkeypatch):
    """Legacy config.json (predates --byol-subdir-name) has no
    byol_subdir_name key -- must fall back to the --byol-subdir CLI
    default, not crash."""
    orig_dir = bcn.resolve_head_dir(tmp_path, "linear", 0.0, 0)
    cfg = _write_config(orig_dir)
    assert "byol_subdir_name" not in cfg

    captured = {}

    def fake_run_backfill(run_dir, script, extra_args, tmp_out_dir, persist_dir):
        captured["extra_args"] = extra_args

    monkeypatch.setattr(bcn, "_run_backfill", fake_run_backfill)
    monkeypatch.setattr(bcn, "_verify_and_commit", lambda *a, **k: None)
    bcn.backfill_head(tmp_path, tmp_path / "tmp", tmp_path, "linear", 0.0, 0, "fallback_subdir", force=False)

    args = captured["extra_args"]
    idx = args.index("--byol-subdir-name")
    assert args[idx + 1] == "fallback_subdir"


def test_backfill_supervised_skips_cleanly_when_no_run(tmp_path, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(bcn, "_run_backfill", lambda *a, **k: called.append(a))
    bcn.backfill_supervised(tmp_path, tmp_path / "tmp", tmp_path, 0, force=False)
    assert called == []
    assert "no supervised run found" in capsys.readouterr().out


def test_backfill_supervised_builds_correct_args(tmp_path, monkeypatch):
    orig_dir = bcn.supervised_dir(tmp_path, 2)
    _write_config(orig_dir)

    captured = {}

    def fake_run_backfill(run_dir, script, extra_args, tmp_out_dir, persist_dir):
        captured["script"] = script
        captured["extra_args"] = extra_args
        captured["tmp_out_dir"] = tmp_out_dir

    monkeypatch.setattr(bcn, "_run_backfill", fake_run_backfill)
    monkeypatch.setattr(bcn, "_verify_and_commit", lambda *a, **k: None)
    bcn.backfill_supervised(tmp_path, tmp_path / "tmp", tmp_path, 2, force=False)

    assert captured["script"] == "train_supervised.py"
    assert "--byol-subdir-name" not in captured["extra_args"]   # supervised never touches BYOL
    assert captured["tmp_out_dir"] == tmp_path / "tmp" / "fractions" / "Supervised" / "f1" / "cross_val_2"


def test_main_requires_persist_dir(monkeypatch):
    monkeypatch.delenv("PERSIST_DIR", raising=False)
    sys.argv = ["backfill_checkpoints_nested.py", "--fold", "0"]
    with pytest.raises(SystemExit, match="PERSIST_DIR"):
        bcn.main()
