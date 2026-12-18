"""Tests for scripts/summarise_seed_noise.py against a tiny fake
outputs/final_classifiers + outputs/seed_noise tree under tmp_path --
never reads or writes under the real outputs/ tree."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import summarise_seed_noise as sn  # noqa: E402

N_CLASSES = 5
GROUP = "Linear_encoder"
SW = "0.1"


def _write_cell(path, macro_f1, probs):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": macro_f1, "class_names":
                    ["FRI", "FRII", "Hybrids", "Spirals", "Relaxed doubles"]}, fh)
    np.save(path / "test_probs.npy", probs)


def _confident_probs(y_test, n_classes, strength=0.9):
    """Rows mostly-correct one-hot-ish probabilities (same shape every
    call) -- enough to give a well-defined (non-NaN, non-degenerate)
    PR-AUC for classes actually present in y_test."""
    n = len(y_test)
    probs = np.full((n, n_classes), (1.0 - strength) / (n_classes - 1), dtype=np.float64)
    probs[np.arange(n), y_test] = strength
    return probs


def _build_fake_tree(tmp_path):
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "data" / "preprocessed" / "lotss"
    data_dir.mkdir(parents=True)

    # 10 sources, all "initial_pure" (exactly one of the first 5 cols set):
    # 5x FRI, 4x FRII, 1x Hybrids -- classes 3/4 never appear (their PR-AUC
    # column is skipped as undefined, not fatal).
    labels_full = np.zeros((10, 20), dtype=np.int64)
    class_ids = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
    for i, c in enumerate(class_ids):
        labels_full[i, c] = 1
    np.save(data_dir / "labels_filtered.npy", labels_full)

    splits_dir = repo_root / "outputs" / "data_splits" / "2" / "cross_val_0"
    splits_dir.mkdir(parents=True)
    test_idx = np.arange(10)
    np.save(splits_dir / "test_idx.npy", test_idx)

    y_test = np.array(class_ids)  # argmax over the 5 "initial" cols == class_ids here

    # Baseline replicate (training_seed 2): both pipelines, both sw values,
    # this one group -- values deliberately distinct trans vs ind.
    _write_cell(
        repo_root / "outputs" / "final_classifiers" / "wsup" / GROUP / "sw0.1_f1_labelfix" / "cross_val_0",
        macro_f1=0.70, probs=_confident_probs(y_test, N_CLASSES, strength=0.9))
    _write_cell(
        repo_root / "outputs" / "inductive" / "final_classifiers" / "wsup" / GROUP / "sw0.1_f1_labelfix" / "cross_val_0",
        macro_f1=0.60, probs=_confident_probs(y_test, N_CLASSES, strength=0.7))

    # Seed-noise replicates 3/4: transductive has both; inductive only has
    # seed 3 (seed 4 deliberately MISSING -- exercises the n/a path).
    _write_cell(
        repo_root / "outputs" / "seed_noise" / "transductive" / "final_classifiers" / "wsup" / GROUP
        / "sw0.1_f1_labelfix" / "cross_val_0" / "training_seed_3",
        macro_f1=0.72, probs=_confident_probs(y_test, N_CLASSES, strength=0.85))
    _write_cell(
        repo_root / "outputs" / "seed_noise" / "transductive" / "final_classifiers" / "wsup" / GROUP
        / "sw0.1_f1_labelfix" / "cross_val_0" / "training_seed_4",
        macro_f1=0.68, probs=_confident_probs(y_test, N_CLASSES, strength=0.88))
    _write_cell(
        repo_root / "outputs" / "seed_noise" / "inductive" / "final_classifiers" / "wsup" / GROUP
        / "sw0.1_f1_labelfix" / "cross_val_0" / "training_seed_3",
        macro_f1=0.58, probs=_confident_probs(y_test, N_CLASSES, strength=0.65))

    return repo_root, data_dir


def test_baseline_only_mean_matches_single_value(tmp_path):
    """With --seeds [2] only, mean == the single replicate's own value and
    std/SE are both n/a (n<2)."""
    repo_root, data_dir = _build_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2], baseline_seed=2)
    assert "| linear | encoder | 0.1 | macro_f1 | 1 | 1 | 0.7000 | n/a | 0.6000 | n/a | 0.1000 | n/a |" in report


def test_three_replicates_macro_f1_mean_std_and_delta(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)

    trans_vals = np.array([0.70, 0.72, 0.68])
    expected_mean = trans_vals.mean()
    expected_std = trans_vals.std(ddof=1)
    assert f"{expected_mean:.4f}" == "0.7000"
    assert sn.fmt(expected_mean) in report
    assert sn.fmt(expected_std) in report

    # inductive only has 2/3 replicates (seed 4 missing) -- n_ind must say 2.
    row_line = [l for l in report.splitlines() if l.startswith("| linear | encoder | 0.1 | macro_f1")][0]
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    # classifier, input, sw, metric, n_trans, n_ind, trans_mean, trans_std, ind_mean, ind_std, delta, se, ratio
    assert cells[4] == "3"
    assert cells[5] == "2"
    assert cells[9] != "n/a"  # ind_std defined (n_ind == 2)


def test_missing_replicate_is_na_not_crash(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    # Entire sw=0.0 cell is missing on both sides/every seed for this group.
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)
    row_line = [l for l in report.splitlines() if l.startswith("| linear | encoder | 0.0 | macro_f1")][0]
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    assert cells[4] == "0"
    assert cells[5] == "0"
    assert cells[6] == "n/a"  # trans_mean
    assert cells[10] == "n/a"  # delta


def test_pr_auc_is_recomputed_and_finite(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)
    row_line = [l for l in report.splitlines() if l.startswith("| linear | encoder | 0.1 | pr_auc")][0]
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    assert cells[6] != "n/a"  # trans_mean pr_auc computed, not read from a long.csv
    assert 0.0 <= float(cells[6]) <= 1.0


def test_per_replicate_raw_values_section_lists_each_seed(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)
    assert "### Linear_encoder (linear, encoder)" in report
    assert "| training_seed_2 | training_seed_3 | training_seed_4 |" in report
    assert "| transductive | 0.1 | macro_f1 | 0.7000 | 0.7200 | 0.6800 |" in report
    assert "| inductive | 0.1 | macro_f1 | 0.6000 | 0.5800 | n/a |" in report


# ── --baseline-seed must be one of --seeds (2026-12-18 incident: SEEDS=3 4
#    forwarded to --seeds dropped training_seed_2, silently reporting n=2
#    everywhere instead of n=3) ──────────────────────────────────────────────

def test_validate_seeds_raises_when_baseline_not_included():
    with pytest.raises(ValueError, match="not in --seeds"):
        sn._validate_seeds([3, 4], 2)


def test_validate_seeds_passes_when_baseline_included():
    sn._validate_seeds([2, 3, 4], 2)  # must not raise


def test_build_report_raises_when_baseline_not_in_seeds(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    with pytest.raises(ValueError, match="not in --seeds"):
        sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[3, 4], baseline_seed=2)


# ── missing cells report the exact path tried, to stderr ──────────────────

def test_missing_cell_reports_attempted_path_to_stderr(tmp_path, capsys):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)
    captured = capsys.readouterr()
    assert "missing cell" in captured.err
    assert "group=Linear_encoder sw=0.0 seed=2" in captured.err
    expected_path = (
        repo_root / "outputs" / "final_classifiers" / "wsup" / "Linear_encoder" / "sw0.0_f1" / "cross_val_0")
    assert str(expected_path) in captured.err


# ── Welch's t-test replaces |Delta|/SE -- cross-checked against scipy's own
#    ttest_ind_from_stats(equal_var=False) reference implementation ───────

def test_welch_t_and_p_matches_scipy_reference():
    from scipy import stats as _stats
    trans_mean, trans_std, n_trans = 0.70, 0.02, 3
    ind_mean, ind_std, n_ind = 0.65, 0.03, 3
    delta = trans_mean - ind_mean
    se = float(np.sqrt(trans_std ** 2 / n_trans + ind_std ** 2 / n_ind))
    t_stat, p_val = sn.welch_t_and_p(trans_std, n_trans, ind_std, n_ind, delta, se)
    ref = _stats.ttest_ind_from_stats(
        trans_mean, trans_std, n_trans, ind_mean, ind_std, n_ind, equal_var=False)
    assert t_stat == pytest.approx(ref.statistic, abs=1e-9)
    assert p_val == pytest.approx(ref.pvalue, abs=1e-9)


def test_welch_t_and_p_is_na_when_se_undefined():
    t_stat, p_val = sn.welch_t_and_p(float("nan"), 1, float("nan"), 1, 0.1, float("nan"))
    assert t_stat != t_stat  # NaN
    assert p_val != p_val


def test_summary_table_has_t_and_p_columns_not_ratio(tmp_path):
    repo_root, data_dir = _build_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2, 3, 4], baseline_seed=2)
    assert "| Δ | SE | t | p |" in report
    assert "\\|Δ\\|/SE" not in report
    row_line = [l for l in report.splitlines() if l.startswith("| linear | encoder | 0.1 | macro_f1")][0]
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    # classifier, input, sw, metric, n_trans, n_ind, trans_mean, trans_std, ind_mean, ind_std, delta, se, t, p
    assert len(cells) == 14
    assert cells[12] != "n/a"  # t defined (n_trans == n_ind == 2 here)
    assert 0.0 <= float(cells[13]) <= 1.0  # p is a valid probability


# ── Backbone-level table: mean macro F1 over the five classifiers sharing
#    an input, then Delta/SE/t per (input, sw) ─────────────────────────────

GROUPS_ENCODER = ["Linear_encoder", "MLP1_encoder", "MLP2_encoder", "KNN_encoder", "RF_encoder"]


def _build_backbone_fake_tree(tmp_path):
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "data" / "preprocessed" / "lotss"
    data_dir.mkdir(parents=True)

    labels_full = np.zeros((10, 20), dtype=np.int64)
    class_ids = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2]
    for i, c in enumerate(class_ids):
        labels_full[i, c] = 1
    np.save(data_dir / "labels_filtered.npy", labels_full)

    splits_dir = repo_root / "outputs" / "data_splits" / "2" / "cross_val_0"
    splits_dir.mkdir(parents=True)
    np.save(splits_dir / "test_idx.npy", np.arange(10))
    y_test = np.array(class_ids)

    trans_f1 = [0.60, 0.62, 0.64, 0.58, 0.66]
    ind_f1 = [0.50, 0.52, 0.54, 0.48, 0.56]
    for group, f1 in zip(GROUPS_ENCODER, trans_f1):
        _write_cell(
            repo_root / "outputs" / "final_classifiers" / "wsup" / group / "sw0.1_f1_labelfix" / "cross_val_0",
            macro_f1=f1, probs=_confident_probs(y_test, N_CLASSES, strength=0.8))
    for group, f1 in zip(GROUPS_ENCODER, ind_f1):
        _write_cell(
            repo_root / "outputs" / "inductive" / "final_classifiers" / "wsup" / group / "sw0.1_f1_labelfix" / "cross_val_0",
            macro_f1=f1, probs=_confident_probs(y_test, N_CLASSES, strength=0.8))
    return repo_root, data_dir


def test_backbone_level_mean_over_five_classifiers(tmp_path):
    repo_root, data_dir = _build_backbone_fake_tree(tmp_path)
    report = sn.build_report(repo_root, Path("outputs/seed_noise"), data_dir, seeds=[2], baseline_seed=2)

    assert "## Backbone-level: mean macro F1 over the five classifiers" in report

    trans_mean = float(np.mean([0.60, 0.62, 0.64, 0.58, 0.66]))
    ind_mean = float(np.mean([0.50, 0.52, 0.54, 0.48, 0.56]))
    assert f"| transductive | encoder | 0.1 | {sn.fmt(trans_mean)} |" in report
    assert f"| inductive | encoder | 0.1 | {sn.fmt(ind_mean)} |" in report

    row_line = [l for l in report.splitlines() if l.startswith("| encoder | 0.1 |")][0]
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    # input, sw, n_trans, n_ind, trans_mean, ind_mean, delta, se, t
    assert cells[2] == "1"
    assert cells[3] == "1"
    assert cells[4] == sn.fmt(trans_mean)
    assert cells[5] == sn.fmt(ind_mean)
    assert cells[6] == sn.fmt(trans_mean - ind_mean)
    assert cells[7] == "n/a"  # SE undefined, n=1 on each side
    assert cells[8] == "n/a"  # t undefined for the same reason
