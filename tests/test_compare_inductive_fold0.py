"""Tests for scripts/compare_inductive_fold0.py against tiny fake
long.csv/means.csv/selection_*.json trees under tmp_path -- never reads or
writes under the real outputs/ or outputs/inductive/ trees."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_inductive_fold0 as cif  # noqa: E402

CLASS_NAMES = ["FRI", "FRII", "Hybrids"]


def _write_long_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task", "model", "sw", "f", "fold", "label_set", "input",
                  "test_macro_f1", "test_pr_auc", "f1_per_class_recomputed", "class_names"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            full = {"task": "wsup", "f": "1.0", "fold": "0", "label_set": "initial_pure",
                     "class_names": json.dumps(CLASS_NAMES)}
            full.update(r)
            w.writerow(full)


def _row(model, sw, input_, macro_f1, pr_auc, per_class):
    return {"model": model, "sw": sw, "input": input_,
            "test_macro_f1": str(macro_f1), "test_pr_auc": str(pr_auc),
            "f1_per_class_recomputed": json.dumps(per_class)}


def _write_means_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task", "model", "input", "sw", "f", "test_macro_f1_std"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            full = {"task": "wsup", "f": "1.0"}
            full.update(r)
            w.writerow(full)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh)


def _build_fake_roots(tmp_path):
    """Builds a minimal, DELIBERATELY asymmetric pair of trees:
      - (linear, 0.1, encoder) exists on transductive only
      - (knn, 0.1, encoder) exists on inductive only
      - KNN_encoder group selection exists on transductive only
    so the missing-cells section has something real to report."""
    trans_root = tmp_path / "trans"
    ind_root = tmp_path / "ind"

    _write_long_csv(trans_root / "final_classifiers" / "summary" / "long.csv", [
        _row("linear", "0.0", "encoder", 0.60, 0.65, [0.7, 0.8, 0.5]),
        _row("linear", "0.1", "encoder", 0.62, 0.66, [0.72, 0.81, 0.52]),
        _row("knn", "0.0", "encoder", 0.55, 0.60, [0.65, 0.75, 0.45]),
    ])
    _write_long_csv(ind_root / "final_classifiers" / "summary" / "long.csv", [
        _row("linear", "0.0", "encoder", 0.58, 0.63, [0.69, 0.79, 0.49]),
        _row("knn", "0.0", "encoder", 0.50, 0.58, [0.60, 0.70, 0.40]),
        _row("knn", "0.1", "encoder", 0.52, 0.59, [0.61, 0.71, 0.41]),
    ])
    _write_means_csv(trans_root / "final_classifiers" / "summary" / "means.csv", [
        {"model": "linear", "input": "encoder", "sw": "0.0", "test_macro_f1_std": "0.02"},
        {"model": "linear", "input": "encoder", "sw": "0.1", "test_macro_f1_std": "0.03"},
        {"model": "knn", "input": "encoder", "sw": "0.0", "test_macro_f1_std": "0.015"},
    ])

    _write_json(trans_root / "grid_byol" / "selection" / "selection_v1_fold0.json", {
        "selected_config": "pd128_qext_v1_wd1e-3_lrstep", "best_f1": 0.65,
        "tied_configs": ["pd128_qext_v1_wd1e-3_lrstep", "pd512_qext_v1_wd1e-3_lrstep"],
    })
    _write_json(ind_root / "grid_byol" / "selection" / "selection_v1_fold0.json", {
        "selected_config": "pd128_qext_v1_wd1e-3_lrstep", "best_f1": 0.67,
        "tied_configs": ["pd128_qext_v1_wd1e-3_lrstep"],
    })

    _write_json(trans_root / "grid_classifiers" / "selection" / "selection_Linear_encoder_fold0.json",
                {"selected_config": "lin_a", "best_f1": 0.68})
    _write_json(ind_root / "grid_classifiers" / "selection" / "selection_Linear_encoder_fold0.json",
                {"selected_config": "lin_a", "best_f1": 0.66})
    _write_json(trans_root / "grid_classifiers" / "heads" / "lin_a" / "fold_0" / "config.json",
                {"input": "encoder", "hidden": "", "aug": "off", "lr": 0.001, "wd": 0.1,
                 "batch_size": 64, "scheduler": "none"})
    _write_json(ind_root / "grid_classifiers" / "heads" / "lin_a" / "fold_0" / "config.json",
                {"input": "encoder", "hidden": "", "aug": "off", "lr": 0.003, "wd": 0.0,
                 "batch_size": 64, "scheduler": "none"})

    # KNN_encoder deliberately only selected on the transductive side.
    _write_json(trans_root / "grid_classifiers" / "selection" / "selection_KNN_encoder_fold0.json",
                {"selected_config": "knn_a", "best_f1": 0.60})
    _write_json(trans_root / "grid_classifiers" / "knn_rf" / "knn_a" / "fold_0" / "config.json",
                {"input": "encoder", "classifier": "knn", "knn_k": 10, "knn_weights": "uniform"})

    return trans_root, ind_root


def test_build_report_values_and_missing_cells(tmp_path):
    trans_root, ind_root = _build_fake_roots(tmp_path)
    trans_summary_dir = trans_root / "final_classifiers" / "summary"
    ind_summary_dir = ind_root / "final_classifiers" / "summary"

    report = cif.build_report(trans_summary_dir, ind_summary_dir, trans_root, ind_root)

    # main table: present-on-both cell shows real delta
    assert "| linear | 0.0 | 0.6000 | 0.5800 | +0.0200 | 0.0200 | 0.6500 | 0.6300 | +0.0200 |" in report
    # present-transductive-only cell shows n/a for inductive, not a dropped row
    assert "| linear | 0.1 | 0.6200 | n/a | n/a | 0.0300 | 0.6600 | n/a | n/a |" in report
    # present-inductive-only cell shows n/a for transductive
    assert "| knn | 0.1 | n/a | 0.5200 | n/a | n/a | n/a | 0.5900 | n/a |" in report

    # per-class table picked up the class names and a real per-class delta
    assert "#### FRI" in report
    assert "| linear | 0.0 | 0.7000 | 0.6900 | +0.0100 |" in report

    # BYOL selection table
    assert "pd128_qext_v1_wd1e-3_lrstep" in report
    assert "pd512_qext_v1_wd1e-3_lrstep" in report  # a tied config, transductive side

    # group selection: Linear_encoder hyperparameters differ (lr/wd) -> flagged
    assert "**Linear_encoder**  _(differs)_" in report
    assert "| lr | 0.001 | 0.003 |" in report

    # missing-cells section must mention the asymmetric cells AND the
    # KNN_encoder group that was never selected on the inductive side
    assert "## 6. Missing cells" in report
    assert "main_table | linear | 0.1 | encoder | inductive" in report
    assert "main_table | knn | 0.1 | encoder | transductive" in report
    assert "group_selection | KNN_encoder | - | - | inductive" in report


def test_main_writes_only_the_requested_file(tmp_path):
    trans_root, ind_root = _build_fake_roots(tmp_path)
    out_path = tmp_path / "report_dir" / "06_comparison.md"

    before = {p for p in tmp_path.rglob("*") if p.is_file()}

    sys.argv = [
        "compare_inductive_fold0.py",
        "--transductive-root", str(trans_root),
        "--inductive-root", str(ind_root),
        "--out", str(out_path),
    ]
    cif.main()

    after = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert after - before == {out_path}, f"unexpected files written: {after - before}"
    assert out_path.is_file()
    assert "# Inductive fold-0 vs transductive comparison" in out_path.read_text()
