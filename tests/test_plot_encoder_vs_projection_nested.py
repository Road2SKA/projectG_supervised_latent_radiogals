"""Tests for scripts/plot_encoder_vs_projection_nested.py against a tiny
fake long.csv -- never touches a real tree or input_comparison.csv (which
does not exist for the nested pipeline)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import plot_encoder_vs_projection_nested as pvn  # noqa: E402


def _long_row(task, model, sw, f, fold, input_, **metrics):
    row = {"task": task, "model": model, "sw": sw, "f": f, "fold": fold, "input": input_}
    row.update(metrics)
    return row


def _build_long_df(model, sw=0.0, f=1.0, task="wsup", n_folds=5, metric_val=0.5):
    rows = []
    for input_ in ("encoder", "projection"):
        for fold in range(n_folds):
            # tiny per-fold spread so _fold_interval's p16/p84 isn't degenerate
            val = metric_val + (0.01 if input_ == "projection" else 0.0) + 0.001 * fold
            rows.append(_long_row(task, model, sw, f, fold, input_,
                                   test_macro_f1=val, test_accuracy=val,
                                   test_precision=val, test_recall=val,
                                   test_roc_auc=val, test_pr_auc=val, test_ece=val))
    return pd.DataFrame(rows)


def test_build_per_input_data_matches_fold_interval_directly():
    df = _build_long_df("linear")
    data = pvn.build_per_input_data(df, "wsup", 0.0, 1.0)

    enc_vals = df[df["input"] == "encoder"]["test_macro_f1"].to_numpy()
    expected_mean, expected_lo, expected_hi = pvn._fold_interval(enc_vals)
    mean, lo, hi = data[("linear", "encoder", "test_macro_f1")]
    assert mean == pytest.approx(expected_mean)
    assert lo == pytest.approx(expected_lo)
    assert hi == pytest.approx(expected_hi)

    # projection rows must be present and distinct from encoder's.
    proj_mean, _, _ = data[("linear", "projection", "test_macro_f1")]
    assert proj_mean != mean


def test_build_per_input_data_filters_by_task_sw_f():
    df = pd.concat([
        _build_long_df("linear", sw=0.0, f=1.0, task="wsup"),
        _build_long_df("linear", sw=0.1, f=1.0, task="wsup", metric_val=0.9),
        _build_long_df("linear", sw=0.0, f=1.0, task="fractions", metric_val=0.2),
    ], ignore_index=True)

    data = pvn.build_per_input_data(df, "wsup", 0.0, 1.0)
    mean, _, _ = data[("linear", "encoder", "test_macro_f1")]
    assert mean == pytest.approx(0.5, abs=0.05)   # the wsup/sw=0.0 cell, not the other two


def test_build_per_input_data_empty_when_no_matching_rows():
    df = _build_long_df("linear", sw=0.0, f=1.0, task="wsup")
    data = pvn.build_per_input_data(df, "wsup", 0.9, 1.0)   # sw=0.9 never written
    assert data == {}


def test_main_writes_pdf_against_fake_prod_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    summary_dir = tmp_path / "outputs" / "production_nested_seed2_pbn" / "summary"
    summary_dir.mkdir(parents=True)

    df = pd.concat([_build_long_df(m) for m in pvn._MODEL_ORDER], ignore_index=True)
    df.to_csv(summary_dir / "long.csv", index=False)

    sys.argv = ["plot_encoder_vs_projection_nested.py"]
    pvn.main()

    out_path = summary_dir / "encoder_vs_projection_dumbbell_wsup_sw0_f1.pdf"
    assert out_path.exists()


def test_main_errors_clearly_if_long_csv_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    sys.argv = ["plot_encoder_vs_projection_nested.py"]
    with pytest.raises(SystemExit, match="run scripts/summarise_production_seed2.py"):
        pvn.main()


def test_main_errors_clearly_if_no_matching_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    summary_dir = tmp_path / "outputs" / "production_nested_seed2_pbn" / "summary"
    summary_dir.mkdir(parents=True)
    _build_long_df("linear").to_csv(summary_dir / "long.csv", index=False)

    sys.argv = ["plot_encoder_vs_projection_nested.py", "--sw", "0.9"]
    with pytest.raises(SystemExit, match="nothing to plot"):
        pvn.main()
