"""Tests for scripts/summarise_production_seed2.py's nested-layout
extension (--layout nested, main_nested() and everything it calls) against
a small fake outputs/production_nested_seed2/-shaped tree -- never touches
the real tree. Uses label_set="fri_vs_frii" (2 classes) throughout to keep
the fake dataset small.
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import summarise_production_seed2 as sps  # noqa: E402

N_FOLDS = 5
CLASS_NAMES = ["FRI", "FRII"]


def _make_dataset(persist_root):
    """20 images, 2 per fold's test set (fri_vs_frii pure: every row has
    exactly one of columns 0/1 set)."""
    n = 20
    labels = np.zeros((n, 20), dtype=np.int8)
    labels[::2, 0] = 1   # FRI
    labels[1::2, 1] = 1  # FRII
    data_dir = persist_root / "data" / "preprocessed" / "lotss"
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "labels_filtered.npy", labels)

    splits_root = persist_root / "outputs" / "data_splits" / "2"
    for k in range(N_FOLDS):
        split_dir = splits_root / f"cross_val_{k}"
        split_dir.mkdir(parents=True, exist_ok=True)
        test_idx = np.array([4 * k, 4 * k + 1], dtype=np.int64) % n
        train_idx = np.array([i for i in range(n) if i not in test_idx], dtype=np.int64)
        np.save(split_dir / "test_idx.npy", test_idx)
        np.save(split_dir / "train_idx.npy", train_idx)
        # _mean_n_train_test_final() reads train_final_idx_f{f}.npy (the
        # file --split-mode final actually trains on), not train_idx.npy --
        # every test in this module uses f=1.0, so train_idx.npy itself is
        # a fine stand-in for THAT f (see test_paired_csv_nested_uses_f_
        # specific_n_train below for an f=0.1-sized fixture that exercises
        # the actual f-dependence of this file).
        np.save(split_dir / "train_final_idx_f1.npy", train_idx)
    return labels


def _backbone_dir(persist_root, config, sw, f, labelfix, fold):
    suffix = "_labelfix" if labelfix else ""
    return (persist_root / "outputs" / "final_byol" / "byol_runs" /
            f"{config}_sw{sw}_f{f}{suffix}" / "data_seed_2" / "training_seed_2" /
            f"cross_val_{fold}")


def _make_run(persist_root, labels, task, group, run_suffix, fold, f, run_dir=None,
               y_true_override=None):
    """Writes one cross_val_<fold>/{test_metrics,test_probs,config}.json
    trio for (task, group, run_suffix). `f` selects which 2 rows of the
    fake dataset are "this run's test set" (same convention as
    _make_dataset's per-fold test_idx -- always fold's own 2 rows,
    regardless of label fraction f, since this fake dataset is too small
    to subset further)."""
    out_dir = persist_root / "outputs" / "production_nested_seed2" / task / group / run_suffix / f"cross_val_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_idx = np.load(persist_root / "outputs" / "data_splits" / "2" / f"cross_val_{fold}" / "test_idx.npy")
    y_true = labels[test_idx][:, :2].argmax(axis=1) if y_true_override is None else y_true_override

    rng = np.random.default_rng(fold + hash(group) % 1000)
    probs = rng.dirichlet([1, 1], size=len(y_true))
    # nudge probs so argmax matches y_true for a deterministic, non-degenerate F1
    for i, y in enumerate(y_true):
        probs[i, y] += 0.5
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)

    test_macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    test_accuracy = float(accuracy_score(y_true, preds))
    f1_per_class = f1_score(y_true, preds, average=None, zero_division=0,
                             labels=[0, 1]).tolist()

    with open(out_dir / "test_metrics.json", "w") as fh:
        json.dump({
            "test_macro_f1": test_macro_f1, "test_accuracy": test_accuracy,
            "test_f1_per_class": f1_per_class, "n_test": len(y_true),
            "class_names": CLASS_NAMES,
        }, fh)
    np.save(out_dir / "test_probs.npy", probs)

    config = {"label_set": "fri_vs_frii", "f": f}
    if run_dir is not None:
        config["run_dir"] = str(run_dir)
    if group not in ("Supervised",):
        config["input"] = group.split("_")[1]
    with open(out_dir / "config.json", "w") as fh:
        json.dump(config, fh)


@pytest.fixture
def persist_root(tmp_path, monkeypatch):
    labels = _make_dataset(tmp_path)
    # _TestTargetCache's data_dir default is bound to the real project's
    # data/preprocessed/lotss at class-definition time (same for every
    # --prod-dir, by design -- see its docstring), so monkeypatching the
    # DEFAULT_DATA_DIR module constant alone would NOT affect it (a
    # function's default argument value, unlike a name looked up in the
    # function body, isn't re-resolved from the module namespace per
    # call). Replace the class itself with a data_dir-bound partial --
    # load_rows_nested() looks up `_TestTargetCache` from the module
    # namespace at call time, so this IS picked up.
    fake_data_dir = tmp_path / "data" / "preprocessed" / "lotss"
    monkeypatch.setattr(sps, "_TestTargetCache",
                         functools.partial(sps._TestTargetCache, data_dir=fake_data_dir))
    return tmp_path, labels


def test_parse_nested_group():
    assert sps._parse_nested_group("Linear_encoder") == ("linear", "encoder")
    assert sps._parse_nested_group("MLP1_projection") == ("mlp256", "projection")
    assert sps._parse_nested_group("MLP2_encoder") == ("mlp512x256", "encoder")
    assert sps._parse_nested_group("KNN_encoder") == ("knn", "encoder")
    assert sps._parse_nested_group("RF_projection") == ("rf", "projection")
    assert sps._parse_nested_group("Supervised") == ("supervised", None)
    assert sps._parse_nested_group("_scratch") == (None, None)


def test_load_rows_nested_and_means_happy_path(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    assert len(rows) == 5 * 3

    problems = sps.check_backbone_consistency_nested(rows)
    assert problems == []

    means_rows = sps.write_means_csv_nested(rows, tmp_path / "means.csv")
    by_key = {(r["task"], r["model"], r["input"], r["sw"], r["f"]): r for r in means_rows}
    assert by_key[("wsup", "linear", "encoder", 0.0, 1.0)]["n_folds"] == 5
    assert by_key[("wsup", "linear", "encoder", 0.1, 1.0)]["n_folds"] == 5
    assert by_key[("fractions", "supervised", None, None, 1.0)]["n_folds"] == 5
    for r in means_rows:
        assert 0.0 <= r["test_accuracy_mean"] <= 1.0


def test_contamination_is_caught_and_fails_loudly(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        # sw=0.1 but backbone is NOT _labelfix -- must be flagged.
        bad_backbone = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.1_f1", fold, 1.0, run_dir=bad_backbone)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    problems = sps.check_backbone_consistency_nested(rows)
    assert len(problems) == 5
    assert all("NOT a _labelfix backbone" in reason for _r, reason in problems)


def test_sw0_backbone_never_requires_labelfix(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    assert sps.check_backbone_consistency_nested(rows) == []


def test_means_csv_warns_but_does_not_exit_on_incomplete_group(persist_root, capsys):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(3):  # only 3/5 folds -- incomplete
        bb = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    assert len(rows) == 3
    means_rows = sps.write_means_csv_nested(rows, tmp_path / "means.csv")  # must not raise/exit
    assert means_rows[0]["n_folds"] == 3
    assert "n_folds=3 (expected 5)" in capsys.readouterr().out


def test_paired_csv_nested_both_comparison_families(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")

    comparisons = {r["comparison"] for r in out_rows}
    assert any("vs Supervised" in c and "sw=0" in c and "sw=0.1" not in c for c in comparisons)
    assert any("sw=0.1" in c and "vs Supervised" in c for c in comparisons)
    assert any("sw=0.1" in c and "vs sw=0" in c for c in comparisons)
    assert skipped == []

    # every row must carry both the corrected t-test p and the Wilcoxon p
    for r in out_rows:
        assert "p" in r and "p_wilcoxon" in r
        assert not np.isnan(r["p_wilcoxon"]) or np.allclose(r["diffs"], 0.0)

    # every row carries its family/sw/f tags; p_holm is restricted to the
    # Macro-F1-only Holm pool (sw==0.0 for heads_vs_supervised) -- a
    # per-class-F1 row, or a sw>0-vs-Supervised Macro F1 row, legitimately
    # has NO p_holm (never part of any Holm family).
    for r in out_rows:
        assert r["family"] in ("heads_vs_supervised", "sw_vs_sw0")
        in_holm_pool = (r["metric"] == "Macro F1"
                        and (r["family"] != "heads_vs_supervised" or r["sw"] == 0.0))
        if not in_holm_pool:
            assert "p_holm" not in r
            continue
        if np.isnan(r["p"]):
            assert np.isnan(r["p_holm"])
        else:
            assert r["p_holm"] >= r["p"] - 1e-9
    families_seen = {r["family"] for r in out_rows}
    assert families_seen == {"heads_vs_supervised", "sw_vs_sw0"}
    # this fixture's sw=0.1-vs-Supervised row (metric Macro F1) IS in the
    # pool for sw_vs_sw0 but NOT for heads_vs_supervised's own sw=0.1 row
    # (that family only pools sw=0) -- confirms the restriction is real,
    # not vacuously true because no sw>0 rows exist in this fixture.
    sw01_vs_sup = [r for r in out_rows if r["family"] == "heads_vs_supervised"
                   and r["metric"] == "Macro F1" and r["sw"] == 0.1]
    assert sw01_vs_sup and "p_holm" not in sw01_vs_sup[0]

    import csv as _csv
    with open(tmp_path / "paired.csv") as fh:
        header = next(_csv.reader(fh))
    assert "family" in header and "p_holm" in header and "sw" in header and "f" in header


def test_paired_csv_nested_reports_incomplete_comparison_as_skipped(persist_root, capsys):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
    # Supervised deliberately left incomplete (only 2/5 folds).
    for fold in range(2):
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")

    assert len(skipped) == 1
    assert "vs Supervised" in skipped[0][0]
    assert out_rows == []
    assert "comparison(s) skipped" in capsys.readouterr().out


def test_paired_csv_nested_includes_task_column(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, _skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")

    assert out_rows  # sanity: something was actually written
    for r in out_rows:
        assert r["task"] == "wsup"

    import csv as _csv
    with open(tmp_path / "paired.csv") as fh:
        header = next(_csv.reader(fh))
    assert header[0] == "task"


def test_paired_csv_nested_task_disambiguates_colliding_comparison_strings(persist_root):
    """Two DIFFERENT tasks ("wsup" and "fri_vs_frii") at the exact same
    (model, input, sw, f) produce IDENTICAL "comparison" strings (no task
    component in the string itself) -- the "task" column must still let a
    caller tell the two rows apart."""
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        for task in ("wsup", "fri_vs_frii"):
            _make_run(tmp_path, labels, task, "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
            _make_run(tmp_path, labels, task, "Linear_encoder", "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        # Supervised only exists under "fractions" (wsup's own vs-Supervised
        # comparison reads it from there) -- "fri_vs_frii" has no Supervised
        # run of its own in this fixture, so its "vs Supervised" family is
        # expected to be skipped; irrelevant to what this test checks (the
        # sw=0.1-vs-sw=0 family, present for both tasks).
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")
    assert all("vs Supervised" in s[0] for s in skipped)

    sw_vs_0 = [r for r in out_rows if r["comparison"].endswith("sw=0.1 vs sw=0") and r["metric"] == "Macro F1"]
    tasks_seen = {r["task"] for r in sw_vs_0}
    assert tasks_seen == {"wsup", "fri_vs_frii"}
    # the two colliding rows must be independently selectable by (comparison, metric, task).
    assert len(sw_vs_0) == 2


def test_paired_csv_nested_holm_correction_matches_manual_computation(persist_root):
    """The "family" grouping actually drives the Holm correction -- re-run
    suplat.eval.paired_stats.holm_correction() by hand over exactly the
    p-values reported for each family and check write_paired_csv_nested()
    produced the SAME adjusted values (not just "p_holm >= p")."""
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        for group in ("Linear_encoder", "MLP1_encoder"):
            _make_run(tmp_path, labels, "wsup", group, "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
            _make_run(tmp_path, labels, "wsup", group, "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, _skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")

    from suplat.eval.paired_stats import holm_correction
    for family in ("heads_vs_supervised", "sw_vs_sw0"):
        fam_rows = [r for r in out_rows if r["family"] == family and r["metric"] == "Macro F1"
                    and (family != "heads_vs_supervised" or r["sw"] == 0.0)
                    and (family != "sw_vs_sw0" or not (r["task"] == "fractions" and r["f"] == 1.0))]
        assert len(fam_rows) > 1, f"expected multiple rows in family {family}'s Holm pool for a real test"
        expected = holm_correction([r["p"] for r in fam_rows])
        for r, exp_p in zip(fam_rows, expected):
            assert r["p_holm"] == pytest.approx(exp_p, nan_ok=True)


def test_paired_csv_nested_n_train_test_is_constant_regardless_of_f(persist_root):
    """The Nadeau-Bengio n_test/n_train term must be the FIXED k-dependent
    constant 1/(k-1) (k=5 -> 0.25, correction 1/5+1/4=0.45) for EVERY
    comparison, regardless of f -- not something read per-f from
    train_final_idx_f{f}.npy (a short-lived, reverted refinement: the
    correction models the outer-CV fold-overlap structure, which a label
    fraction doesn't change -- see _mean_n_train_test_final()'s
    docstring). Checks both a small-f and f=1 comparison give the IDENTICAL
    se_corr, matching corrected_resampled_ttest() called by hand with the
    constant (4.0, 1.0)."""
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "fractions", "Linear_encoder", "sw0.0_f0.1", fold, 0.1, run_dir=bb_sw0)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f0.1", fold, 0.1)
        _make_run(tmp_path, labels, "fractions", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")
    assert skipped == []

    row_f01 = next(r for r in out_rows if r["metric"] == "Macro F1"
                   and r["family"] == "heads_vs_supervised" and r["f"] == 0.1)
    row_f1 = next(r for r in out_rows if r["metric"] == "Macro F1"
                  and r["family"] == "heads_vs_supervised" and r["f"] == 1.0)

    from suplat.eval.paired_stats import corrected_resampled_ttest
    for row in (row_f01, row_f1):
        _, _, se_expected, _, p_expected, _ = corrected_resampled_ttest(row["diffs"], 4.0, 1.0)
        assert row["se_corr"] == pytest.approx(se_expected)
        assert row["p"] == pytest.approx(p_expected, nan_ok=True)

    # The underlying diffs differ between the f=0.1 and f=1 fixtures (random
    # per fold), so this isn't a tautology: the point is the SE FORMULA
    # (n_train=4, n_test=1) is identical for both regardless of f.


def test_mean_n_train_test_final_is_constant_1_over_k_minus_1():
    n_train, n_test = sps._mean_n_train_test_final(n_folds=5)
    assert n_test / n_train == pytest.approx(0.25)
    assert 1.0 / 5 + n_test / n_train == pytest.approx(0.45)


def test_paired_csv_nested_sw_vs_sw0_excludes_fractions_f1_duplicate(persist_root):
    """fractions' own f=1 cell is the SAME underlying run as wsup's f=1 cell
    (2026-12-09 fix) -- the sw_vs_sw0 Holm pool must count that hypothesis
    once (via wsup), not twice (via wsup AND fractions). Both rows still
    get WRITTEN to paired.csv (nothing deleted) -- only fractions' f=1 row
    is excluded from the Holm pool (no p_holm)."""
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        for task in ("wsup", "fractions"):
            _make_run(tmp_path, labels, task, "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
            _make_run(tmp_path, labels, task, "Linear_encoder", "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows, _skipped = sps.write_paired_csv_nested(rows, tmp_path, tmp_path / "paired.csv")

    sw_vs_0 = [r for r in out_rows if r["family"] == "sw_vs_sw0" and r["metric"] == "Macro F1"
               and r["comparison"].endswith("sw=0.1 vs sw=0")]
    by_task = {r["task"]: r for r in sw_vs_0}
    assert set(by_task) == {"wsup", "fractions"}

    assert "p_holm" in by_task["wsup"]
    assert "p_holm" not in by_task["fractions"]
    # both rows still carry the real stats (nothing deleted, just excluded from Holm).
    assert "mean_diff" in by_task["fractions"] and "p" in by_task["fractions"]


def test_input_comparison_csv_nested_per_input_and_paired_rows(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        bb = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb)
        _make_run(tmp_path, labels, "wsup", "Linear_projection", "sw0.0_f1", fold, 1.0, run_dir=bb)
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows = sps.write_input_comparison_csv_nested(rows, tmp_path, tmp_path / "input_comparison.csv")

    per_input = [r for r in out_rows if r["row_type"] == "per_input"]
    paired = [r for r in out_rows if r["row_type"] == "paired"]

    # encoder + projection, 7 metrics each -> 14 per_input rows; none from Supervised.
    assert {r["input"] for r in per_input} == {"encoder", "projection"}
    assert all(r["task"] == "wsup" and r["model"] == "linear" and r["f"] == 1.0 for r in per_input)
    assert len(per_input) == 2 * len(sps.MEAN_STD_METRICS)

    # exactly one paired (projection vs encoder, Macro F1) row for this cell.
    assert len(paired) == 1
    assert paired[0]["task"] == "wsup"
    assert paired[0]["comparison"] == "Linear probe (sw=0, f=1): projection vs encoder"
    assert "mean_diff" in paired[0]
    assert paired[0]["family"] == "encoder_vs_projection"
    # a single-row family: Holm correction over m=1 is a no-op (p_holm == p).
    assert paired[0]["p_holm"] == pytest.approx(paired[0]["p"], nan_ok=True)

    import csv as _csv
    with open(tmp_path / "input_comparison.csv") as fh:
        header = next(_csv.reader(fh))
    assert "task" in header and "f" in header and "family" in header and "p_holm" in header


def test_input_comparison_csv_nested_excludes_supervised(persist_root):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(N_FOLDS):
        _make_run(tmp_path, labels, "fractions", "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows = sps.write_input_comparison_csv_nested(rows, tmp_path, tmp_path / "input_comparison.csv")
    assert out_rows == []


def test_input_comparison_csv_nested_warns_on_incomplete_folds(persist_root, capsys):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    for fold in range(3):  # only 3/5 -- incomplete
        bb = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows = sps.write_input_comparison_csv_nested(rows, tmp_path, tmp_path / "input_comparison.csv")

    per_input = [r for r in out_rows if r["row_type"] == "per_input"]
    assert per_input and all(r["n_folds"] == 3 for r in per_input)
    assert "n_folds=3 (expected 5)" in capsys.readouterr().out
    # paired row needs BOTH inputs complete at 5 folds -- encoder alone, incomplete -> skipped.
    assert [r for r in out_rows if r["row_type"] == "paired"] == []


def test_main_nested_end_to_end_writes_all_outputs_and_reports_missing(persist_root, capsys):
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"
    summary_dir = prod_root / "summary"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        _make_run(tmp_path, labels, "wsup", "Linear_encoder", "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)

    summary_dir.mkdir(parents=True, exist_ok=True)  # main()'s own job, not main_nested()'s
    sps.main_nested(tmp_path, prod_root, summary_dir)

    out = capsys.readouterr().out
    assert "NESTED LAYOUT completion check" in out
    assert "Missing heads cells" in out  # everything else is still missing -- must be reported
    assert (summary_dir / "long.csv").is_file()
    assert (summary_dir / "means.csv").is_file()
    assert (summary_dir / "paired.csv").is_file()
    assert (summary_dir / "table_nested_wsup.tex").is_file()
    assert (summary_dir / "input_comparison.csv").is_file()
    assert (summary_dir / "pooled_tests.csv").is_file()


def test_pooled_tests_csv_two_rows_and_diffs_match_manual_pooling(persist_root):
    """write_pooled_tests_csv() pools PER FOLD FIRST (over heads x inputs x
    {wsup,fri_vs_frii,multilabel}), THEN runs one NB test on the 5 resulting
    fold-level values -- recompute that per-fold pooling by hand from the
    loaded rows and check it matches each row's own "diffs" exactly (not
    just "2 rows exist")."""
    tmp_path, labels = persist_root
    prod_root = tmp_path / "outputs" / "production_nested_seed2"

    models = ["Linear", "MLP1", "MLP2"]
    inputs = ["encoder", "projection"]
    tasks = ["wsup", "fri_vs_frii", "multilabel"]
    sup_tasks = ["fractions", "fri_vs_frii", "multilabel"]  # wsup's Supervised cell lives under "fractions"

    for fold in range(N_FOLDS):
        bb_sw0 = _backbone_dir(tmp_path, "cfgA", "0.0", "1", labelfix=False, fold=fold)
        bb_sw1 = _backbone_dir(tmp_path, "cfgA", "0.1", "1", labelfix=True, fold=fold)
        for task in tasks:
            for model in models:
                for input_ in inputs:
                    group = f"{model}_{input_}"
                    _make_run(tmp_path, labels, task, group, "sw0.0_f1", fold, 1.0, run_dir=bb_sw0)
                    _make_run(tmp_path, labels, task, group, "sw0.1_f1_labelfix", fold, 1.0, run_dir=bb_sw1)
        for sup_task in sup_tasks:
            _make_run(tmp_path, labels, sup_task, "Supervised", "f1", fold, 1.0)

    rows = sps.load_rows_nested(prod_root, tmp_path)
    out_rows = sps.write_pooled_tests_csv(rows, tmp_path / "pooled_tests.csv")
    assert len(out_rows) == 2
    assert out_rows[0]["comparison"].endswith("sw=0.1 vs sw=0")
    assert out_rows[1]["comparison"].endswith("sw=0 vs Supervised")

    # Manual per-fold pooling, independent of write_pooled_tests_csv()'s own code.
    f1 = {}  # (task, model, input, sw, fold) -> test_macro_f1
    sup = {}  # (task, fold) -> test_macro_f1
    for r in rows:
        if r["model"] == "supervised":
            sup[(r["task"], r["fold"])] = r["test_macro_f1"]
        else:
            f1[(r["task"], r["model"], r["input"], r["sw"], r["fold"])] = r["test_macro_f1"]

    model_keys = ["linear", "mlp256", "mlp512x256"]
    expected_sw_diffs, expected_sup_diffs = [], []
    for fold in range(N_FOLDS):
        sw_vals, sup_vals = [], []
        for task in tasks:
            sup_task = "fractions" if task == "wsup" else task
            for model in model_keys:
                for input_ in inputs:
                    sw_vals.append(f1[(task, model, input_, 0.1, fold)] - f1[(task, model, input_, 0.0, fold)])
                    sup_vals.append(f1[(task, model, input_, 0.0, fold)] - sup[(sup_task, fold)])
        expected_sw_diffs.append(float(np.mean(sw_vals)))
        expected_sup_diffs.append(float(np.mean(sup_vals)))

    np.testing.assert_allclose(out_rows[0]["diffs"], expected_sw_diffs)
    np.testing.assert_allclose(out_rows[1]["diffs"], expected_sup_diffs)
    assert out_rows[0]["df"] == 4  # k=5 folds -> df=4, same NB convention as everywhere else
