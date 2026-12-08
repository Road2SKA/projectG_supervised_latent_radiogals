"""Tests for scripts/plot_forest_seed2_nested.py against a tiny fake
paired.csv -- never touches a real tree. Matplotlib figure creation is
exercised end-to-end via main() (Agg backend, headless-safe); correctness
of row lookup / the task-disambiguation fix is tested directly against
build_forest_data()/_lookup()."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import plot_forest_seed2_nested as pfn  # noqa: E402

FIELDNAMES = ["task", "comparison", "metric", "mean_diff", "ci_lo", "ci_hi", "n_pos",
              "p_pos", "diffs", "p_uncorrected", "p_wilcoxon", "std_diff", "se_corr",
              "t", "p", "df"]


def _row(comparison, metric, task="wsup", mean_diff=0.05, ci_lo=0.01, ci_hi=0.09, p_pos=0.9):
    return {
        "task": task, "comparison": comparison, "metric": metric, "mean_diff": mean_diff,
        "ci_lo": ci_lo, "ci_hi": ci_hi, "n_pos": 4, "p_pos": p_pos,
        "diffs": json.dumps([0.01, 0.02, 0.03, 0.04, 0.05]),
        "p_uncorrected": 0.1, "p_wilcoxon": 0.1, "std_diff": 0.02, "se_corr": 0.01,
        "t": 1.0, "p": 0.1, "df": 4,
    }


def _write_paired_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def test_nested_comparison_strings_match_write_paired_csv_nested_format():
    vs_sw0, vs_sup = pfn.nested_comparison_strings("linear", "encoder", 0.1, 1.0)
    assert vs_sw0 == "Linear probe (encoder, f=1): sw=0.1 vs sw=0"
    assert vs_sup == "Linear probe (encoder, sw=0.1, f=1) vs Supervised"


def test_build_forest_data_finds_populated_rows(tmp_path):
    rows = []
    for clf_key in pfn._CLF_KEYS:
        vs_sw0, vs_sup = pfn.nested_comparison_strings(clf_key, "encoder", 0.1, 1.0)
        for row_name in pfn._ROW_NAMES:
            met = "Macro F1" if row_name == "Macro" else f"F1 ({row_name})"
            rows.append(_row(vs_sw0, met))
            rows.append(_row(vs_sup, met))

    import pandas as pd
    df = pd.DataFrame(rows)
    df["diffs"] = df["diffs"].apply(json.loads)

    data_w0, data_sup = pfn.build_forest_data(df, "encoder", 0.1, 1.0, "wsup")
    for clf_display in pfn._CLF_ORDER:
        for row_name in pfn._ROW_NAMES:
            assert data_w0[(clf_display, row_name)] is not None
            assert data_sup[(clf_display, row_name)] is not None


def test_build_forest_data_reports_missing_rows_as_none(tmp_path, capsys):
    import pandas as pd
    df = pd.DataFrame([], columns=FIELDNAMES)
    df["diffs"] = df["diffs"] if "diffs" in df else []

    data_w0, data_sup = pfn.build_forest_data(df, "encoder", 0.1, 1.0, "wsup")
    assert all(v is None for v in data_w0.values())
    assert all(v is None for v in data_sup.values())
    out = capsys.readouterr().out
    assert "WARNING forest plot" in out


def test_lookup_disambiguates_same_comparison_metric_by_task(tmp_path):
    """Two rows sharing the SAME comparison+metric but with DIFFERENT task
    values (the exact collision write_paired_csv_nested()'s comparison
    string -- model/input/sw/f only -- cannot avoid on its own) must each
    be found correctly via the task column, not raise and not pick the
    wrong one."""
    import pandas as pd
    vs_sw0, _ = pfn.nested_comparison_strings("linear", "encoder", 0.1, 1.0)
    df = pd.DataFrame([
        _row(vs_sw0, "Macro F1", task="wsup", mean_diff=0.11),
        _row(vs_sw0, "Macro F1", task="fri_vs_frii", mean_diff=0.99),
    ])
    df["diffs"] = df["diffs"].apply(json.loads)

    wsup_row = pfn._lookup(df, "linear", "Macro", "encoder", 0.1, 1.0, vs_supervised=False, task="wsup")
    other_row = pfn._lookup(df, "linear", "Macro", "encoder", 0.1, 1.0, vs_supervised=False, task="fri_vs_frii")
    assert wsup_row["mean"] == pytest.approx(0.11)
    assert other_row["mean"] == pytest.approx(0.99)


def test_lookup_raises_on_true_duplicate_same_task(tmp_path):
    """Two rows with the SAME comparison+metric+task (a genuine duplicate,
    not the task-collision case) must still raise -- the task filter
    disambiguates legitimate collisions, it doesn't mask real duplicates."""
    import pandas as pd
    vs_sw0, _ = pfn.nested_comparison_strings("linear", "encoder", 0.1, 1.0)
    df = pd.DataFrame([_row(vs_sw0, "Macro F1", task="wsup"),
                        _row(vs_sw0, "Macro F1", task="wsup", mean_diff=0.99)])
    df["diffs"] = df["diffs"].apply(json.loads)

    with pytest.raises(ValueError, match="AMBIGUOUS"):
        pfn._lookup(df, "linear", "Macro", "encoder", 0.1, 1.0, vs_supervised=False, task="wsup")


def test_build_forest_data_only_uses_rows_for_the_requested_task(tmp_path):
    """A row for a different task at the SAME comparison/metric must not
    leak into the requested task's data."""
    import pandas as pd
    vs_sw0, vs_sup = pfn.nested_comparison_strings("linear", "encoder", 0.1, 1.0)
    rows = [
        _row(vs_sw0, "Macro F1", task="wsup", mean_diff=0.11),
        _row(vs_sup, "Macro F1", task="wsup", mean_diff=0.12),
        _row(vs_sw0, "Macro F1", task="fri_vs_frii", mean_diff=0.77),
    ]
    df = pd.DataFrame(rows)
    df["diffs"] = df["diffs"].apply(json.loads)

    data_w0, _ = pfn.build_forest_data(df, "encoder", 0.1, 1.0, "wsup")
    assert data_w0[(pfn._CLF_ORDER[0], "Macro")]["mean"] == pytest.approx(0.11)


def test_main_writes_pdf_against_fake_prod_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    paired_csv = tmp_path / "outputs" / "final_classifiers" / "summary" / "paired.csv"
    rows = []
    for clf_key in pfn._CLF_KEYS:
        vs_sw0, vs_sup = pfn.nested_comparison_strings(clf_key, "encoder", 0.1, 1.0)
        for row_name in pfn._ROW_NAMES:
            met = "Macro F1" if row_name == "Macro" else f"F1 ({row_name})"
            rows.append(_row(vs_sw0, met))
            rows.append(_row(vs_sup, met))
    _write_paired_csv(paired_csv, rows)

    sys.argv = ["plot_forest_seed2_nested.py"]
    pfn.main()

    out_path = paired_csv.parent / "paired_comparisons_forest_wsup_encoder_sw0.1_f1.pdf"
    assert out_path.exists()


def test_main_errors_clearly_if_paired_csv_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    sys.argv = ["plot_forest_seed2_nested.py"]
    with pytest.raises(SystemExit, match="run scripts/summarise_production_seed2.py"):
        pfn.main()
