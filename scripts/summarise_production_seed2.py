"""
summarise_production_seed2.py — summarise the seed-2 production test
results (jobs/sbatch_prod_heads_seed2.sh + jobs/sbatch_prod_supervised_seed2.sh
output directories, or their _v2 counterparts — see --prod-dir).

CPU only — this just walks directories and reads JSON/writes CSV.

Before writing anything, main() runs check_backbone_consistency() over
EVERY row found (every model, every task, both inputs -- not just the
main-output subset): each non-Supervised run's own BYOL backbone
(config.json's "run_dir") must be pretrained at exactly that run's own
(sw, f), with no exception. This guards against the bug fixed 2026-12-04
(see outputs/production_seed2_v2/_invalid_wrong_backbone/README.txt): a
prod job that read embeddings from a backbone pretrained at a DIFFERENT
(sw, f) than the run's own, silently -- the classifier-side --f was
correct, only the embeddings weren't. Hard-exits (reporting every
mismatch found, not just the first) before writing any output if the
check fails.

--prod-dir (default "production_seed2") selects which
$PERSIST_DIR/outputs/<prod-dir>/ tree to summarise — e.g.
"production_seed2_v2" for jobs/sbatch_prod_heads_seed2_v2.sh +
jobs/sbatch_prod_supervised_seed2_v2.sh's output (same tree shape, just the
grids_seed1_v2/ selection instead of grids_seed1_test/'s). Everything below
is otherwise unchanged by --prod-dir.

--layout {v2, nested} (default "v2"): "nested" summarises
outputs/production_nested_seed2/ (jobs/sbatch_prod_{heads,supervised,knn_rf}_nested_seed2_v1.sh)
instead -- a different enough directory shape (group names already encode
model x input, e.g. "Linear_encoder"/"KNN_projection", rather than a
separate per-head --input selection; sw>0 cells live under a "_labelfix"
run-suffix; the run set is often PARTIALLY complete, not an error state)
that it gets its own load/check/write functions (main_nested() and
everything it calls) rather than forcing the v2 functions above to grow
conditionals. Column/file names are kept identical where the data means
the same thing (task, model, sw, f, fold, test_macro_f1, ... in long.csv;
comparison, metric, mean_diff, p, p_wilcoxon, ... in paired.csv) so
notebooks/classification_v2.ipynb will eventually only need a path change,
not a rewrite, when it switches to the nested outputs. See main_nested()
for the full list of ways this differs from the v2 path:
  - "model" is parsed out of the group name (e.g. "MLP1_encoder" ->
    model="mlp256", input="encoder") via the SAME lowercase keys as
    suplat.display_names.DISPLAY_NAMES, not a separate --input selection
    file -- grids_seed1_v2/selection_main.json does not apply here.
  - sw>0 rows MUST read from a "_labelfix" backbone (the 2026-12-07 early-
    stop-contamination fix) -- reuses
    check_nested_production.is_prelabelfix_contaminated() and hard-exits
    (fail loudly, not a warning) if any row violates this.
  - Missing cells are EXPECTED (many runs are still in flight) and are
    reported explicitly (reusing check_nested_production.check_completion()'s
    own expected-cell enumeration and per-path listing) rather than
    silently dropped or treated as a hard error -- means_csv_nested() warns
    (does not exit) on an incomplete (<5-fold) group, and
    paired_csv_nested() skips (reporting) any comparison where either side
    isn't a complete 5-fold group.
  - Paired comparisons are the general "every group vs Supervised at the
    same f" and "every sw>0 vs sw=0 for the same group and f" (not v2's
    fixed sw=0.1-at-f=1-only pair), each row carrying BOTH the Nadeau-Bengio
    corrected paired t-test (`p`) and a Wilcoxon signed-rank p-value
    (`p_wilcoxon`, suplat.eval.paired_stats.paired_comparison()'s new field
    -- note the smallest attainable two-sided Wilcoxon p at 5 folds is
    0.0625, so a non-significant p_wilcoxon here is not informative on its
    own; report alongside `p`, never instead of it).
  - paired.csv carries an explicit "task" column (2026-12-08) -- the
    "comparison" string (model/input/sw/f only) has no task component, so
    two different tasks sharing the same (model, input, sw, f) would
    otherwise produce IDENTICAL comparison strings with nothing to
    disambiguate them by; consumers must filter on (comparison, metric,
    task) together. input_comparison.csv (2026-12-08, previously missing
    for nested entirely) is write_input_comparison_csv_nested()'s sibling
    of write_input_comparison_csv() -- same row_type "per_input"/"paired"
    schema, but general over every (task, model, sw, f) cell rather than
    v2's one fixed (task="wsup", f=1, sw in {0.0, 0.1}) cell, since nested
    always carries both encoder and projection as parallel rows already.

Directory layout read (both have the SAME depth: task/X/Y/cross_val_<i>/,
so one glob covers both):
  outputs/<prod-dir>/<task>/<model>/<run>/cross_val_<i>/test_metrics.json
      heads: model in {linear, mlp256, mlp512x256}; run = "sw<sw>_f<f>".
  outputs/<prod-dir>/<task>/supervised/f<f>/cross_val_<i>/test_metrics.json
      model == "supervised"; no sw dimension (train_supervised.py has no
      --run-dir / BYOL-run choice at all).
Top-level dirs starting with "_" (the _smoke/_smoke_sup smoke-test trees
from jobs/sbatch_smoke_{head,supervised}_seed2.sh) are explicitly skipped —
they don't have a cross_val_<i> level anyway (so the glob below structurally
can't match them), but the check is kept for clarity/robustness in case
that ever changes.

"f" (and label_set) are read from each run's own config.json rather than
re-parsed from the directory name — config.json already stores the exact
value --f was given as, with no float-string-formatting ambiguity. "sw" has
no equivalent in config.json (it's purely a choice of which BYOL run's
embeddings to use, external to train_head.py's own config), so it's parsed
from the "sw<sw>_f<f>" run-directory name via regex; "sw" is None for
supervised rows.

Beyond what test_metrics.json itself stores (test_macro_f1, test_accuracy),
this also recomputes, from each run's own test_probs.npy plus the test-set
targets (re-derived from data/preprocessed/lotss/labels_filtered.npy +
--splits-dir/test_idx.npy + --label-set, via suplat.data.label_sets, the
same way scripts/train_head.py / scripts/train_supervised.py themselves
derived y_test — see _TestTargetCache below): macro precision, macro
recall, macro ROC-AUC (one-vs-rest) and macro PR-AUC (both computed
per-class, averaged over classes where the test fold actually has both
outcomes present), and ECE (15 bins; top-label confidence calibration for
single-label runs, per-class probability calibration averaged over classes
for multi-label runs — see _ece()/_compute_extra_test_metrics()). Each
run's recomputed macro F1 is asserted to match test_metrics.json's own
test_macro_f1 (tolerance 1e-9) as a consistency check on this
re-derivation.

Every head (linear/mlp256/mlp512x256) has exactly one --input selected for
MAIN results in outputs/grids_seed1_v2/selection_main.json
(scripts/summarise_grid_seed1.py's v2 selection) -- currently ENCODER for
every head, per the project's SSL convention (classifiers read the
backbone; the projection head serves only the BYOL training objective).
outputs/grids_seed1_v2/selection.json (the ORIGINAL per-model-pooled
selection, which picked projection for linear and MLP2) is left
unchanged on disk as a record and is no longer read by this script.
jobs/sbatch_prod_heads_input_seed2_v2.sh and
jobs/sbatch_prod_heads_encoder_seed2_v2.sh together cover every (task, sw,
f) cell at each head's encoder config, under sw<sw>_f<f>_input-encoder/ so
neither ever overwrites the original projection-based runs at the plain
sw<sw>_f<f>/ path (those stay as the appendix comparison, read only via
input_comparison.csv below). jobs/sbatch_prod_knn_rf_seed2_v2.sh trains
KNN/RF (model dirs "knn"/"rf", scripts/train_knn_rf.py) at BOTH inputs the
same way (no single "selected" one to reuse there). main() therefore
restricts to {linear, mlp256, mlp512x256, supervised} (MAIN_OUTPUT_MODELS)
at each head's selected (encoder) input (see _load_selected_inputs()) for
every output EXCEPT input_comparison.csv, which is the one place KNN/RF and
both inputs are wanted. write_means_csv()/write_paired_csv() also fold
"input" into their own grouping keys defensively, so an un-filtered `rows`
passed in by mistake would error loudly (two 5-fold groups) rather than
silently average into one 10-fold group.

Writes to outputs/<prod-dir>/summary/:
  long.csv   — one row per (task, model, sw, f, fold), selected-input rows
               only: all test metrics, including the recomputed ones above.
  means.csv  — mean/n_folds per (task, model, sw, f), selected-input rows
               only, for test macro F1, accuracy, precision, recall,
               ROC-AUC, PR-AUC and ECE. Exits with an ERROR (not a warning)
               for any cell whose n_folds != 5.
  paired.csv — Appendix-B-style corrected paired comparisons (Nadeau &
               Bengio, 2003 resampled t-test + Benavoli et al., 2017
               P(Delta>0) reading — see src/suplat/eval/paired_stats.py),
               for Linear probe / MLP1 / MLP2 on task="wsup"
               f=1 (initial_pure), selected-input rows only: sw=0.1 vs
               sw=0, and sw=0.1 vs Supervised. Macro F1 and per-class F1
               (5 classes) — see write_paired_csv().
  input_comparison.csv — encoder vs projection, task="wsup" f=1, sw in
               {0.0, 0.1}, for the 3 head models PLUS KNN/RF, BOTH inputs:
               per-input mean + 68% interval over folds (7 metrics) plus
               the Appendix-B paired comparison (projection vs encoder,
               Macro F1) — see write_input_comparison_csv().
  table_seed2_selected.tex — one row per (model, sw) for the initial_pure
               label set at f=1, sw in {0, 0.05, 0.1} (Supervised: one row,
               no sw dimension), selected-input rows only — see
               write_table_seed2_selected().
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suplat.data.label_sets import filter_dataset_rows, is_pure_label_set
from suplat.display_names import DISPLAY_NAMES
from suplat.eval.paired_stats import holm_correction, paired_comparison
import check_nested_production as cnp

DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")
N_ECE_BINS = 15
F1_ASSERT_TOLERANCE = 1e-9


class _TestTargetCache:
    """Lazily derives, per (fold, label_set), the filtered test-set targets
    y_test -- aligned 1:1 with that run's test_probs.npy row order, since
    scripts/train_head.py / scripts/train_supervised.py both build
    X_test/test_probs_np by indexing in test_idx's filtered order (never
    positionally). Memoised because every (task, model, sw, f) combination
    sharing a fold and --label-set reads the exact same test_idx.npy.

    outputs/<prod-dir>/ is always the seed-2 production tree (see
    jobs/sbatch_prod_{heads,supervised}_seed2{,_v2}.sh), so --splits-dir is
    always outputs/data_splits/2/cross_val_<fold>/ -- never seed-1's.
    """

    def __init__(self, persist_dir, data_dir=DEFAULT_DATA_DIR):
        self._persist_dir = persist_dir
        self._labels_full = np.load(data_dir / "labels_filtered.npy")
        self._cache = {}

    def get(self, fold, label_set):
        key = (fold, label_set)
        if key not in self._cache:
            splits_dir = self._persist_dir / "outputs" / "data_splits" / "2" / f"cross_val_{fold}"
            test_idx_raw = np.load(splits_dir / "test_idx.npy")
            is_pure = is_pure_label_set(label_set)
            _, y_test = filter_dataset_rows(
                self._labels_full, test_idx_raw, label_set, is_pure, assert_filtered=False)
            self._cache[key] = (y_test, is_pure)
        return self._cache[key]


def _ece(confidences, corrects, n_bins=N_ECE_BINS):
    """Expected Calibration Error: equal-width [0, 1] bins on `confidences`;
    per-bin |mean(corrects) - mean(confidences)|, weighted by bin occupancy.
    `corrects` is 1/0 -- "predicted class was right" for top-label ECE, or
    "class is actually present" for per-class probability calibration (both
    reduce to the same reliability-curve definition)."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confidences)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi) if lo > 0 else \
            (confidences >= lo) & (confidences <= hi)
        if not in_bin.any():
            continue
        ece += (in_bin.sum() / n) * abs(corrects[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)


def _macro_binary_metric(y_target, probs, metric_fn, n_classes):
    """Per-class binary `metric_fn(y_true_col, score_col)` (ROC-AUC or
    PR-AUC), averaged over classes where the test fold has both outcomes
    present for that class -- undefined classes (common for rare classes in
    a 5-fold-split test set) are skipped rather than erroring. NaN if every
    class is undefined."""
    scores = []
    for c in range(n_classes):
        y_col = y_target[:, c]
        if len(np.unique(y_col)) < 2:
            continue
        scores.append(metric_fn(y_col, probs[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


def _compute_extra_test_metrics(y_test, is_pure, n_classes, probs, stored_f1, context):
    """Recomputes macro precision/recall/ROC-AUC/PR-AUC/ECE from `probs`
    (test_probs.npy) and `y_test` (see _TestTargetCache). Asserts the
    macro F1 recomputed here with the IDENTICAL call used by
    scripts/train_head.py / scripts/train_supervised.py to produce
    test_metrics.json's own test_macro_f1 (same average='macro',
    zero_division=0, no explicit `labels=`) matches `stored_f1` within
    F1_ASSERT_TOLERANCE -- a consistency check on the y_test re-derivation,
    not a tolerance for genuine disagreement."""
    if is_pure:
        preds = probs.argmax(axis=1)
        y_target = np.eye(n_classes, dtype=np.float32)[y_test]
        confidences = probs.max(axis=1)
        corrects = (preds == y_test).astype(np.float64)
        ece = _ece(confidences, corrects)
    else:
        preds = (probs >= 0.5).astype(np.float32)
        y_target = y_test
        ece = float(np.mean([
            _ece(probs[:, c], y_target[:, c].astype(np.float64)) for c in range(n_classes)
        ]))

    recomputed_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    if abs(recomputed_f1 - stored_f1) > F1_ASSERT_TOLERANCE:
        raise AssertionError(
            f"{context}: recomputed macro F1 ({recomputed_f1!r}) != stored "
            f"test_macro_f1 ({stored_f1!r}) beyond tolerance {F1_ASSERT_TOLERANCE}")

    # Per-class F1, recomputed from probs/y_test here (not read back from
    # test_metrics.json's own test_f1_per_class) -- used by the Appendix-B
    # paired comparisons below, which need per-fold per-class F1 values
    # derived straight from test_probs.npy, matching
    # notebooks/classification.ipynb's _s54_per_class_folds().
    f1_per_class_recomputed = f1_score(
        y_test, preds, average=None, zero_division=0, labels=list(range(n_classes))
    ).tolist()

    return {
        "test_precision": float(precision_score(y_test, preds, average="macro", zero_division=0)),
        "test_recall": float(recall_score(y_test, preds, average="macro", zero_division=0)),
        "test_roc_auc": _macro_binary_metric(y_target, probs, roc_auc_score, n_classes),
        "test_pr_auc": _macro_binary_metric(y_target, probs, average_precision_score, n_classes),
        "test_ece": ece,
        "f1_per_class_recomputed": f1_per_class_recomputed,
    }


_SELECTED_INPUT_JSON_KEY = {"linear": "linear head", "mlp256": "MLP 256", "mlp512x256": "MLP 512x256"}


def _load_selected_inputs(persist_dir):
    """{"linear": "encoder", "mlp256": "encoder", "mlp512x256": "encoder"}
    -- the --input selected per head in
    outputs/grids_seed1_v2/selection_main.json (scripts/summarise_grid_seed1.py's
    v2 selection, encoder-for-every-head policy -- see that script's "3c.
    selection_main.json" step). NOT outputs/grids_seed1_v2/selection.json:
    that file is left unchanged on disk as a record of the original
    per-model-pooled selection (which picked projection for linear and MLP
    (512, 256)), but every "main results" output here now reads
    selection_main.json instead, per the encoder-for-all-heads decision.
    Every output except input_comparison.csv must use ONLY this input per
    head -- see module docstring and main()."""
    sel_path = persist_dir / "outputs" / "grids_seed1_v2" / "selection_main.json"
    with open(sel_path) as f:
        sel = json.load(f)
    return {dir_name: sel[json_key]["selected"]["input"]
            for dir_name, json_key in _SELECTED_INPUT_JSON_KEY.items()}


def load_rows(prod_root, persist_dir):
    """One dict per test_metrics.json found (outside _*/ smoke trees)."""
    target_cache = _TestTargetCache(persist_dir)
    rows = []
    for test_metrics_path in sorted(prod_root.glob("*/*/*/cross_val_*/test_metrics.json")):
        fold_dir = test_metrics_path.parent     # cross_val_<i>
        y_dir = fold_dir.parent                 # "sw<sw>_f<f>" (heads) or "f<f>" (supervised)
        model_dir = y_dir.parent                # "linear" / "mlp256" / "mlp512x256" / "supervised"
        task_dir = model_dir.parent              # "wsup" / "fractions" / "fri_vs_frii" / "multilabel"
        if task_dir.name.startswith("_"):
            continue  # smoke-test trees — see module docstring

        with open(test_metrics_path) as f:
            test_metrics = json.load(f)
        config_path = fold_dir / "config.json"
        config = json.load(open(config_path)) if config_path.exists() else {}

        model = model_dir.name
        if model == "supervised":
            sw = None
        else:
            m = re.match(r"^sw([\d.]+)_f", y_dir.name)
            sw = float(m.group(1)) if m else None

        fold = int(fold_dir.name.removeprefix("cross_val_"))
        label_set = config.get("label_set")
        class_names = test_metrics.get("class_names")
        probs = np.load(fold_dir / "test_probs.npy")
        y_test, is_pure = target_cache.get(fold, label_set)
        extra = _compute_extra_test_metrics(
            y_test, is_pure, len(class_names), probs, test_metrics.get("test_macro_f1"),
            context=str(fold_dir))

        rows.append({
            "task": task_dir.name,
            "model": model,
            "sw": sw,
            "f": config.get("f"),
            "fold": fold,
            "label_set": label_set,
            "input": config.get("input"),
            "run_dir": config.get("run_dir"),  # None for Supervised (no BYOL backbone at all)
            "test_macro_f1": test_metrics.get("test_macro_f1"),
            "test_accuracy": test_metrics.get("test_accuracy"),
            **extra,
            "n_test": test_metrics.get("n_test"),
            "test_f1_per_class": test_metrics.get("test_f1_per_class"),
            "class_names": class_names,
        })
    return rows


_BACKBONE_NAME_RE = re.compile(r"_sw([\d.]+)_f([\d.]+)(?:_labelfix)?$")


def check_backbone_consistency(rows):
    """Guard against the class of bug fixed on 2026-12-04 (see
    outputs/production_seed2_v2/_invalid_wrong_backbone/README.txt): a prod
    job silently reading embeddings from the WRONG BYOL backbone -- one
    pretrained at a different (sw, f) than the row's own (sw, f) --
    producing a run whose classifier-side --f is correct but whose
    embeddings are not. Runs with no backbone at all (Supervised, which
    has no --run-dir / BYOL embeddings involved) are skipped entirely.

    For every other row, parses (sw, f) back out of its "run_dir" config
    value (".../pd128_..._sw<sw>_f<f>/data_seed_<d>/training_seed_<t>/
    cross_val_<k>", written by scripts/train_head.py and
    scripts/train_knn_rf.py) and asserts BOTH backbone sw == row sw and
    backbone f == row f, UNCONDITIONALLY -- no task- or sw-based
    exception. This is deliberately stricter than "backbone f == 1 is
    always fine for wsup/fri_vs_frii/multilabel, since those tasks always
    train the classifier at f=1 too": that reasoning is still correct (and
    is why no currently-correct wsup/fri_vs_frii/multilabel row ever trips
    this check -- their row "f" is always 1.0, matching a correct
    f=1-pretrained backbone exactly), but phrasing it as an explicit
    exception would have reopened the exact hole this check exists to
    close if anyone naively widened it to "f == 1 is always fine
    regardless of task": empirically, the correct backbone for
    task=="fractions" cells is ALWAYS f-matched regardless of sw,
    confirmed by mlp256's own (correct) sw=0.0 fractions runs, every one
    of which uses a backbone pretrained at that same f, never reusing the
    f=1 one. A naive "backbone f==1 is fine at sw==0" exception would
    silently mask exactly that bug (and, when first considered, would
    have: 40 additional mismatched runs at sw=0.0 were found this way,
    beyond the 80 already known at sw in {0.05, 0.1} -- see the
    quarantine README).

    Returns the list of (row, reason) mismatches found (empty if none).
    Never raises itself -- callers decide what to do with a non-empty list
    (main() hard-exits)."""
    problems = []
    for r in rows:
        run_dir = r.get("run_dir")
        if run_dir is None:
            continue  # Supervised -- no backbone to check
        backbone_name = Path(run_dir).parent.parent.parent.name
        m = _BACKBONE_NAME_RE.search(backbone_name)
        if not m:
            problems.append((r, f"could not parse (sw, f) out of backbone dir name {backbone_name!r}"))
            continue
        backbone_sw, backbone_f = float(m.group(1)), float(m.group(2))

        if backbone_sw != r["sw"]:
            problems.append((r, f"backbone sw={backbone_sw!r} != run sw={r['sw']!r}"))
        elif backbone_f != r["f"]:
            problems.append((r, f"backbone f={backbone_f!r} != run f={r['f']!r}"))
    return problems


def _sort_key(task, model, sw, f):
    """None-safe sort key: sw/f can be None (supervised has no sw; f could
    in principle be missing from a malformed config.json) — None sorts first."""
    return (task, model, sw if sw is not None else -1.0, f if f is not None else -1.0)


# ── 1. long.csv — one row per (task, model, sw, f, fold) ────────────────────
def write_long_csv(rows, path):
    fieldnames = ["task", "model", "sw", "f", "fold", "label_set", "input", "run_dir",
                  "test_macro_f1", "test_accuracy", "test_precision", "test_recall",
                  "test_roc_auc", "test_pr_auc", "test_ece", "n_test",
                  "test_f1_per_class", "f1_per_class_recomputed", "class_names"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: _sort_key(r["task"], r["model"], r["sw"], r["f"]) + (r["fold"],)):
            out = dict(r)
            out["test_f1_per_class"] = json.dumps(out["test_f1_per_class"])
            out["f1_per_class_recomputed"] = json.dumps(out["f1_per_class_recomputed"])
            out["class_names"] = json.dumps(out["class_names"])
            writer.writerow(out)


# Metrics means.csv/long.csv both report mean±std for, across the 5 folds.
MEAN_STD_METRICS = ["test_macro_f1", "test_accuracy", "test_precision", "test_recall",
                    "test_roc_auc", "test_pr_auc", "test_ece"]


# ── 2. means.csv — mean/std/n_folds per (task, model, sw, f) ────────────────
def write_means_csv(rows, path):
    """Returns the written rows (also reused by write_table_seed2_selected()).

    `rows` is expected to already be restricted to each head's selected
    input (see main()/_load_selected_inputs()) -- "input" is still folded
    into the grouping key here too, defensively, so that if an un-filtered
    `rows` with both inputs were ever passed in by mistake, each input would
    form its own 5-row group (triggering the n_folds!=5 error below) instead
    of silently merging into one 10-row group."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["model"], r["sw"], r["f"], r.get("input"))].append(r)

    out_rows = []
    for (task, model, sw, f, input_), grp in sorted(
            groups.items(), key=lambda kv: _sort_key(*kv[0][:4]) + (kv[0][4] or "",)):
        n_folds = len(grp)
        if n_folds != 5:
            sys.exit(f"ERROR: task={task} model={model} sw={sw} f={f} input={input_} "
                      f"has n_folds={n_folds} (expected exactly 5) -- refusing to write "
                      "means.csv with an incomplete or ambiguous (duplicated-input) group.")
        out_row = {"task": task, "model": model, "sw": sw, "f": f, "n_folds": n_folds}
        for metric in MEAN_STD_METRICS:
            # roc_auc/pr_auc can be NaN for a fold (no class had both outcomes
            # present in that fold's test set) -- nanmean/nanstd skip those,
            # warning only if EVERY fold in the group is NaN for this metric.
            vals = np.array([r[metric] for r in grp], dtype=np.float64)
            n_valid = int(np.sum(~np.isnan(vals)))
            if n_valid == 0:
                print(f"WARNING: task={task} model={model} sw={sw} f={f} "
                      f"has no valid folds for {metric} (all NaN)")
                out_row[f"{metric}_mean"] = float("nan")
                out_row[f"{metric}_std"] = float("nan")
                continue
            if n_valid < n_folds:
                print(f"WARNING: task={task} model={model} sw={sw} f={f} "
                      f"{metric} is NaN on {n_folds - n_valid}/{n_folds} folds")
            out_row[f"{metric}_mean"] = float(np.nanmean(vals))
            out_row[f"{metric}_std"] = float(np.nanstd(vals, ddof=1)) if n_valid > 1 else float("nan")
        out_rows.append(out_row)

    fieldnames = ["task", "model", "sw", "f", "n_folds"]
    for metric in MEAN_STD_METRICS:
        fieldnames += [f"{metric}_mean", f"{metric}_std"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return out_rows


# ── 3. paired.csv — Appendix-B corrected paired comparisons ────────────────
# Same statistics as notebooks/classification.ipynb's "4.4 Paired
# Significance Tests" cell (id "s54codecell01") -- the Nadeau & Bengio
# (2003) corrected resampled t-test, with the Benavoli et al. (2017)
# one-sided P(Delta>0) reading -- factored out into
# src/suplat/eval/paired_stats.paired_comparison() (see
# scripts/sanity_check_paired_stats.py for a reproduction check against the
# notebook's own Fig. B.1 numbers). Comparisons: task="wsup", f=1
# (initial_pure), for each of Linear probe / MLP1 / MLP2:
#   - sw=0.1 vs sw=0 (both from task="wsup");
#   - sw=0.1 vs Supervised (Supervised has no sw -- its f=1 cell comes from
#     task="fractions", same as write_table_seed2_selected() uses; see that
#     function's docstring for why "fractions" rather than "wsup").
# Metrics: Macro F1 and per-class F1 (5 classes) -- both from
# f1_per_class_recomputed/test_macro_f1 (recomputed directly from
# test_probs.npy by _compute_extra_test_metrics(), not re-read from
# test_metrics.json). 3 models x 2 comparisons x 6 metrics = 36 rows.
PAIRED_MODELS = ["linear", "mlp256", "mlp512x256"]


def _mean_n_train_test(persist_dir, n_folds=5):
    """Mean, over the data_seed=2 CV folds, of the RAW (unfiltered,
    un-fractioned) train_idx.npy/test_idx.npy sizes -- same files and
    convention as notebooks/classification.ipynb's "_s54_n_train"/
    "_s54_n_test" cell, which feeds the Nadeau & Bengio correction term."""
    n_train, n_test = [], []
    for k in range(n_folds):
        split_dir = persist_dir / "outputs" / "data_splits" / "2" / f"cross_val_{k}"
        n_train.append(len(np.load(split_dir / "train_idx.npy")))
        n_test.append(len(np.load(split_dir / "test_idx.npy")))
    return float(np.mean(n_train)), float(np.mean(n_test))


def _mean_n_train_test_final(n_folds=5):
    """Nested-layout Nadeau & Bengio n_train/n_test term -- REVERTED
    (2026-12-08) to a constant, after a short-lived version of this
    function read the ACTUAL per-(fold, f) train_final_idx_f{f}.npy size.
    That seemed like a more "faithful" n_train but was statistically
    wrong: the NB correction term 1/k + n_test/n_train models the
    CORRELATION between fold-wise error estimates induced by the outer
    k-fold partition's overlapping training sets -- for a plain k-way
    split of ONE fixed dataset, fold i's and fold j's training sets
    overlap in a way fully determined by k alone (train = (k-1)/k of the
    data, test = 1/k, so n_test/n_train = 1/(k-1) regardless of dataset
    size). That overlap structure is fixed by which ROWS are held out as
    test per fold -- it does NOT change when a label fraction f
    subsamples WITHIN each fold's training set: the held-out test rows
    (and therefore the fold-to-fold correlation) are identical regardless
    of f. The train_final_idx_f{f}.npy version inflated the correction by
    up to ~20x at f=0.05 (using the much smaller fractioned-pool size as
    if it were the structural overlap denominator), which modelled
    nothing real about the CV correlation structure -- it just made
    low-f comparisons look far more significant than they are.

    Returns (n_train, n_test) = (n_folds - 1, 1) -- i.e. ANY two values
    whose ratio is exactly 1/(n_folds-1); for n_folds=5 this gives
    n_test/n_train = 1/4 = 0.25, hence correction = 1/5 + 1/4 = 0.45."""
    return float(n_folds - 1), 1.0


def _ordered_fold_metrics(cell_rows, n_folds=5):
    """cell_rows: the long.csv row dicts for one (task, model, sw, f) cell
    (ideally one per fold). Returns a list of n_folds {metric_name: value}
    dicts in fold order (0..n_folds-1) -- "Macro F1" plus "F1 (<class>)" per
    class -- or None if the cell doesn't have exactly folds 0..n_folds-1."""
    by_fold = {r["fold"]: r for r in cell_rows}
    if sorted(by_fold) != list(range(n_folds)):
        return None
    out = []
    for fold in range(n_folds):
        r = by_fold[fold]
        vals = {"Macro F1": r["test_macro_f1"]}
        for i, cname in enumerate(r["class_names"]):
            vals[f"F1 ({cname})"] = r["f1_per_class_recomputed"][i]
        out.append(vals)
    return out


def write_paired_csv(rows, persist_dir, path):
    """`rows` is expected to already be restricted to each head's selected
    input (see main()/_load_selected_inputs()) -- "input" is still folded
    into the grouping key here too, defensively (see write_means_csv())."""
    n_train_mean, n_test_mean = _mean_n_train_test(persist_dir)
    selected_inputs = _load_selected_inputs(persist_dir)

    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["task"], r["model"], r["sw"], r["f"], r.get("input"))].append(r)

    out_rows = []

    def _add(rows_a, rows_b, comparison):
        vals_a = _ordered_fold_metrics(rows_a)
        vals_b = _ordered_fold_metrics(rows_b)
        if vals_a is None or vals_b is None:
            print(f"WARNING: {comparison}: skipped — incomplete fold data "
                  f"({len(rows_a)} vs {len(rows_b)} rows found, need 5 each)")
            return
        for metric in vals_a[0]:
            diffs = np.array([vals_a[k][metric] - vals_b[k][metric] for k in range(5)])
            out_rows.append(paired_comparison(diffs, n_train_mean, n_test_mean, comparison, metric))

    for model in PAIRED_MODELS:
        input_ = selected_inputs[model]
        rows_sw01 = by_cell.get(("wsup", model, 0.1, 1.0, input_), [])
        rows_sw00 = by_cell.get(("wsup", model, 0.0, 1.0, input_), [])
        rows_sup  = by_cell.get(("fractions", "supervised", None, 1.0, None), [])
        _add(rows_sw01, rows_sw00, f"{MODEL_DISPLAY[model]}: w_sup=0.1 vs w_sup=0")
        _add(rows_sw01, rows_sup,  f"{MODEL_DISPLAY[model]} (w_sup=0.1) vs Supervised")

    fieldnames = ["comparison", "metric", "mean_diff", "ci_lo", "ci_hi", "n_pos",
                  "p_pos", "diffs", "p_uncorrected", "p_wilcoxon", "std_diff", "se_corr",
                  "t", "p", "df"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            out = dict(row)
            out["diffs"] = json.dumps(out["diffs"].tolist())
            writer.writerow(out)
    return out_rows


# ── 4. table_seed2_selected.tex ─────────────────────────────────────────────
# Model dir names (as read from the <prod-dir>/<task>/<model>/ path) to the
# display name used in the Model column -- src/suplat/display_names.py's
# DISPLAY_NAMES, shared with scripts/summarise_grid_seed1.py/
# scripts/plot_forest_seed2.py/scripts/plot_encoder_vs_projection.py so a
# label change there (e.g. "MLP1"/"MLP2") propagates everywhere at once.
# DISPLAY_NAMES itself has knn/rf entries too, but MODEL_ORDER below (not
# MODEL_DISPLAY's key set) is what scopes table_seed2_selected.tex (and
# means.csv/paired.csv/long.csv, via main()'s MAIN_OUTPUT_MODELS allowlist)
# to exactly these 4 models -- KNN/RF only ever appear in
# input_comparison.csv (INPUT_COMPARISON_MODELS below) and the
# encoder-vs-projection dumbbell plot that reads it.
MODEL_DISPLAY = DISPLAY_NAMES
MODEL_ORDER = ["linear", "mlp256", "mlp512x256", "supervised"]
SW_VALUES = [0.0, 0.05, 0.1]
TABLE_METRICS = [
    ("test_accuracy", "Accuracy", "max"),
    ("test_macro_f1", "F1", "max"),
    ("test_precision", "Precision", "max"),
    ("test_recall", "Recall", "max"),
    ("test_roc_auc", "ROC-AUC", "max"),
    ("test_pr_auc", "PR-AUC", "max"),
    ("test_ece", "ECE", "min"),
]


# ── 5. input_comparison.csv -- encoder vs projection, Fig. C.1's data ───────
# task="wsup", f=1 (initial_pure), sw in {0.0, 0.1}, for the 3 head models
# (not Supervised -- it has no --input axis). Two row kinds (same file,
# discriminated by "row_type", since csv needs one fixed column set):
#   "per_input": mean + 68% percentile interval (p16/p84) over folds, one
#                row per (model, sw, input, metric) -- fold_interval()'s
#                convention, matching notebooks/classification.ipynb's
#                shared fold_interval()/_ci68() helper (same formula,
#                reimplemented here rather than imported from the notebook).
#   "paired":    Appendix-B corrected paired comparison (projection vs
#                encoder, Macro F1 only -- see src/suplat/eval/paired_stats.py,
#                same machinery as write_paired_csv() above), one row per
#                (model, sw).
INPUT_COMPARISON_MODELS = ["linear", "mlp256", "mlp512x256", "knn", "rf"]
INPUT_VALUES = ["encoder", "projection"]
INPUT_COMPARISON_SW = [0.0, 0.1]


def _fold_interval(values):
    """Mean + 68% percentile interval (p16, p84) across fold values -- same
    convention as notebooks/classification.ipynb's shared fold_interval():
    falls back to (mean-std, mean+std) when fewer than 2 values are
    available. Returns (mean, lo, hi)."""
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        s = float(np.std(arr))
        return mean, mean - s, mean + s
    return mean, float(np.percentile(arr, 16)), float(np.percentile(arr, 84))


def _ordered_single_metric(cell_rows, metric, n_folds=5):
    """cell_rows: the long.csv row dicts for one (model, sw, input) cell.
    Returns a list of `metric` values in fold order (0..n_folds-1), or None
    if the cell doesn't have exactly folds 0..n_folds-1."""
    by_fold = {r["fold"]: r for r in cell_rows}
    if sorted(by_fold) != list(range(n_folds)):
        return None
    return [by_fold[fold][metric] for fold in range(n_folds)]


def write_input_comparison_csv(rows, persist_dir, path):
    n_train_mean, n_test_mean = _mean_n_train_test(persist_dir)

    by_cell = defaultdict(list)
    for r in rows:
        if (r["task"] == "wsup" and r["f"] == 1.0
                and r["model"] in INPUT_COMPARISON_MODELS
                and r["sw"] in INPUT_COMPARISON_SW
                and r.get("input") in INPUT_VALUES):
            by_cell[(r["model"], r["sw"], r["input"])].append(r)

    out_rows = []

    # ── per-input mean + 68% interval, 7 metrics ────────────────────────────
    for model in INPUT_COMPARISON_MODELS:
        for sw in INPUT_COMPARISON_SW:
            for input_value in INPUT_VALUES:
                cell_rows = by_cell.get((model, sw, input_value), [])
                if not cell_rows:
                    print(f"WARNING: no rows for model={model} sw={sw} input={input_value} "
                          "-- skipping from input_comparison.csv")
                    continue
                if len(cell_rows) != 5:
                    print(f"WARNING: model={model} sw={sw} input={input_value} has "
                          f"n_folds={len(cell_rows)} (expected 5)")
                for metric in MEAN_STD_METRICS:
                    vals = np.array([r[metric] for r in cell_rows], dtype=np.float64)
                    vals = vals[~np.isnan(vals)]
                    if len(vals) == 0:
                        continue
                    mean, lo, hi = _fold_interval(vals)
                    out_rows.append({
                        "row_type": "per_input", "model": model, "sw": sw,
                        "input": input_value, "metric": metric,
                        "mean": mean, "lo": lo, "hi": hi, "n_folds": len(vals),
                    })

    # ── paired stats: projection vs encoder, Macro F1, per (model, sw) ──────
    for model in INPUT_COMPARISON_MODELS:
        for sw in INPUT_COMPARISON_SW:
            vals_proj = _ordered_single_metric(by_cell.get((model, sw, "projection"), []),
                                                "test_macro_f1")
            vals_enc = _ordered_single_metric(by_cell.get((model, sw, "encoder"), []),
                                               "test_macro_f1")
            comparison = f"{MODEL_DISPLAY[model]} (sw={sw:g}): projection vs encoder"
            if vals_proj is None or vals_enc is None:
                print(f"WARNING: {comparison}: skipped -- incomplete fold data")
                continue
            diffs = np.array(vals_proj) - np.array(vals_enc)
            paired_row = paired_comparison(diffs, n_train_mean, n_test_mean,
                                            comparison, "Macro F1")
            paired_row["diffs"] = json.dumps(paired_row["diffs"].tolist())
            out_rows.append({"row_type": "paired", "model": model, "sw": sw, **paired_row})

    fieldnames = ["row_type", "model", "sw", "input", "metric", "mean", "lo", "hi", "n_folds",
                  "comparison", "mean_diff", "ci_lo", "ci_hi", "n_pos", "p_pos", "diffs",
                  "p_uncorrected", "p_wilcoxon", "std_diff", "se_corr", "t", "p", "df"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({fn: row.get(fn, "") for fn in fieldnames})
    return out_rows


def write_table_seed2_selected(means_rows, path):
    """One row per (model, sw): heads (linear/mlp256/mlp512x256) at
    task="wsup" (the dedicated sw-sweep task -- f=1, label_set=initial_pure
    for its whole sw range, so filtering it to sw in SW_VALUES is equivalent
    to also filtering on f/label_set), one row per sw in SW_VALUES; and
    Supervised (no sw dimension) at task="fractions", f=1 (its own f=1 cell
    -- the only task producing a Supervised/initial_pure/f=1 row), one row
    total. task="fractions" ALSO has f=1/sw in SW_VALUES cells for the head
    models (same hyperparameters/BYOL run as "wsup", just duplicated under a
    different task name by jobs/sbatch_prod_heads_seed2{,_v2}.sh) -- using
    "wsup" exclusively for heads avoids double-counting those as distinct
    rows. Best value per metric column across ALL rows is bolded (lowest for
    ECE, highest otherwise)."""
    by_key = {(r["model"], r["sw"], r["f"]): r for r in means_rows if r["task"] == "wsup"}
    sup_rows = [r for r in means_rows
                if r["task"] == "fractions" and r["model"] == "supervised" and r["f"] == 1]
    if len(sup_rows) != 1:
        print(f"WARNING: expected exactly 1 Supervised f=1 row for table_seed2_selected.tex, "
              f"found {len(sup_rows)}")

    table_rows = []  # (model, sw_or_None, means_row)
    for model in MODEL_ORDER:
        if model == "supervised":
            if sup_rows:
                table_rows.append((model, None, sup_rows[0]))
            continue
        for sw in SW_VALUES:
            r = by_key.get((model, sw, 1))
            if r is None:
                print(f"WARNING: no task=wsup row for model={model} sw={sw} f=1 "
                      "-- skipping from table_seed2_selected.tex")
                continue
            table_rows.append((model, sw, r))

    best_idx = {}
    for metric, _, direction in TABLE_METRICS:
        vals = [r[f"{metric}_mean"] for _, _, r in table_rows]
        finite = [(i, v) for i, v in enumerate(vals) if not np.isnan(v)]
        if finite:
            best_idx[metric] = (max if direction == "max" else min)(finite, key=lambda iv: iv[1])[0]

    lines = [
        r"\begin{table*}",
        r"  \centering",
        r"\caption{Seed-2 test-set performance (5-fold cross-validation) of the "
        r"selected seed-1 v2 configuration for each model, on the initial\_pure "
        r"label set at $f=1$. Head models (Linear probe, MLP~(256), MLP~(512, "
        r"256)) are shown at warm-start weight $w_{\rm sup} \in \{0, 0.05, 0.1\}$; "
        r"the Supervised classifier has no $w_{\rm sup}$ dimension. Values are "
        r"mean~$\pm$~std across the 5 folds; the best value per column is in "
        r"bold (lowest for ECE).}"
        "\n" r"\label{tab:seed2_selected}",
        r"  \begin{tabular}{llccccccc}",
        r"    \toprule",
        r"    Model & $w_{\rm sup}$ & Accuracy & F1 & Precision & Recall & "
        r"ROC-AUC & PR-AUC & ECE \\",
        r"    \midrule",
    ]
    for i, (model, sw, r) in enumerate(table_rows):
        sw_cell = f"{sw:g}" if sw is not None else "--"
        cells = []
        for metric, _, _ in TABLE_METRICS:
            cell = f"{r[f'{metric}_mean']:.3f} $\\pm$ {r[f'{metric}_std']:.3f}"
            if best_idx.get(metric) == i:
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(f"    {MODEL_DISPLAY[model]} & {sw_cell} & " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n")


# =============================================================================
# NESTED LAYOUT (outputs/production_nested_seed2/) -- see module docstring's
# "--layout" section for the full list of differences from the v2 path above.
# =============================================================================
_NESTED_GROUP_PREFIX_TO_MODEL = {
    "Linear": "linear", "MLP1": "mlp256", "MLP2": "mlp512x256",
    "KNN": "knn", "RF": "rf",
}
_NESTED_RUN_SUFFIX_RE = re.compile(r"^sw([\d.]+)_f[\d.]+(?:_labelfix)?$")


def _parse_nested_group(group_name):
    """"Linear_encoder" -> ("linear", "encoder"); "Supervised" -> ("supervised",
    None); (None, None) if group_name isn't a recognised group dir (e.g. a
    "_"-prefixed scratch dir)."""
    if group_name == "Supervised":
        return "supervised", None
    prefix, sep, input_ = group_name.partition("_")
    if not sep or input_ not in ("encoder", "projection"):
        return None, None
    model = _NESTED_GROUP_PREFIX_TO_MODEL.get(prefix)
    if model is None:
        return None, None
    return model, input_


def load_rows_nested(prod_root, persist_dir):
    """Same row shape as load_rows() (task, model, sw, f, fold, input,
    run_dir, test_macro_f1, ... -- see that function's docstring for what
    each key means), but for production_nested_seed2/'s
    <task>/<group>/<run>/cross_val_<i>/ layout -- "group" (e.g.
    "Linear_encoder") is split into (model, input) via _parse_nested_group().
    Only reads whatever test_metrics.json files actually exist; callers
    report what's missing separately via check_nested_production's own
    completion check (see main_nested()) rather than this function raising
    or inventing placeholder rows."""
    target_cache = _TestTargetCache(persist_dir)
    rows = []
    for test_metrics_path in sorted(prod_root.glob("*/*/*/cross_val_*/test_metrics.json")):
        fold_dir = test_metrics_path.parent      # cross_val_<i>
        y_dir = fold_dir.parent                  # "sw<sw>_f<f>[_labelfix]" or "f<f>"
        group_dir = y_dir.parent                 # e.g. "Linear_encoder" / "Supervised"
        task_dir = group_dir.parent              # "wsup" / "fractions" / "fri_vs_frii" / "multilabel"

        model, input_ = _parse_nested_group(group_dir.name)
        if model is None:
            continue

        with open(test_metrics_path) as f:
            test_metrics = json.load(f)
        config_path = fold_dir / "config.json"
        config = json.load(open(config_path)) if config_path.exists() else {}

        if model == "supervised":
            sw = None
        else:
            m = _NESTED_RUN_SUFFIX_RE.match(y_dir.name)
            sw = float(m.group(1)) if m else None

        fold = int(fold_dir.name.removeprefix("cross_val_"))
        label_set = config.get("label_set")
        class_names = test_metrics.get("class_names")
        probs = np.load(fold_dir / "test_probs.npy")
        y_test, is_pure = target_cache.get(fold, label_set)
        extra = _compute_extra_test_metrics(
            y_test, is_pure, len(class_names), probs, test_metrics.get("test_macro_f1"),
            context=str(fold_dir))

        rows.append({
            "task": task_dir.name, "model": model, "sw": sw, "f": config.get("f"),
            "fold": fold, "label_set": label_set, "input": input_,
            "run_dir": config.get("run_dir"),  # None for Supervised
            "test_macro_f1": test_metrics.get("test_macro_f1"),
            "test_accuracy": test_metrics.get("test_accuracy"),
            **extra,
            "n_test": test_metrics.get("n_test"),
            "test_f1_per_class": test_metrics.get("test_f1_per_class"),
            "class_names": class_names,
        })
    return rows


def check_backbone_consistency_nested(rows):
    """check_backbone_consistency()'s sw/f-match guard (identical logic,
    reusing the SAME _BACKBONE_NAME_RE), PLUS the nested-specific rule: a
    sw>0 row's backbone MUST be a _labelfix backbone. Reuses
    check_nested_production.is_prelabelfix_contaminated() for that second
    check -- the "reuse the check from check_nested_production.py"
    contract, rather than re-deriving the pre-labelfix-contamination rule
    here. Returns (row, reason) mismatches; never raises itself (caller
    hard-exits, same convention as check_backbone_consistency())."""
    problems = []
    for r in rows:
        run_dir = r.get("run_dir")
        if run_dir is None:
            continue  # Supervised -- no backbone to check
        backbone_name = Path(run_dir).parent.parent.parent.name
        m = _BACKBONE_NAME_RE.search(backbone_name)
        if not m:
            problems.append((r, f"could not parse (sw, f) out of backbone dir name {backbone_name!r}"))
            continue
        backbone_sw, backbone_f = float(m.group(1)), float(m.group(2))
        if backbone_sw != r["sw"]:
            problems.append((r, f"backbone sw={backbone_sw!r} != run sw={r['sw']!r}"))
            continue
        if backbone_f != r["f"]:
            problems.append((r, f"backbone f={backbone_f!r} != run f={r['f']!r}"))
            continue
        contaminated = cnp.is_prelabelfix_contaminated(backbone_name)
        if contaminated:
            problems.append((r, f"sw={r['sw']!r} > 0 but backbone {backbone_name!r} is NOT a "
                                 "_labelfix backbone (pre-labelfix, early-stop-contaminated)"))
    return problems


def write_means_csv_nested(rows, path):
    """Like write_means_csv() (same metrics/columns), plus an explicit
    "input" column (never redundant here -- both inputs are always
    present as parallel groups, unlike v2's pre-filtered-to-one-input
    rows). WARNS (does not sys.exit) on an incomplete (<5-fold) group --
    a partially-complete nested production run is the expected state
    while jobs are still in flight, not an error (see module docstring /
    main_nested())."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["model"], r["sw"], r["f"], r.get("input"))].append(r)

    out_rows = []
    for (task, model, sw, f, input_), grp in sorted(
            groups.items(), key=lambda kv: _sort_key(*kv[0][:4]) + (kv[0][4] or "",)):
        n_folds = len(grp)
        if n_folds != 5:
            print(f"WARNING: task={task} model={model} input={input_} sw={sw} f={f} "
                  f"has n_folds={n_folds} (expected 5) -- reporting mean/std over what's there.")
        out_row = {"task": task, "model": model, "input": input_, "sw": sw, "f": f,
                   "n_folds": n_folds}
        for metric in MEAN_STD_METRICS:
            vals = np.array([r[metric] for r in grp], dtype=np.float64)
            n_valid = int(np.sum(~np.isnan(vals)))
            if n_valid == 0:
                out_row[f"{metric}_mean"] = float("nan")
                out_row[f"{metric}_std"] = float("nan")
                continue
            out_row[f"{metric}_mean"] = float(np.nanmean(vals))
            out_row[f"{metric}_std"] = float(np.nanstd(vals, ddof=1)) if n_valid > 1 else float("nan")
        out_rows.append(out_row)

    fieldnames = ["task", "model", "input", "sw", "f", "n_folds"]
    for metric in MEAN_STD_METRICS:
        fieldnames += [f"{metric}_mean", f"{metric}_std"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return out_rows


def write_paired_csv_nested(rows, persist_dir, path):
    """Two comparison families (requirement: general, not v2's one fixed
    pair), each over every (task, model, input, sw, f) cell actually
    present:
      - every group vs Supervised at the SAME f (Supervised has no "wsup"
        task of its own -- its f=1 cell lives under task="fractions" -- so
        a "wsup" cell's Supervised comparison reads the "fractions" row at
        the same f, same convention write_paired_csv()/
        write_table_seed2_selected() already use for v2).
      - every sw>0 vs sw=0 for the SAME (task, model, input, f).
    Both use _ordered_fold_metrics() unchanged (None if a cell isn't a
    complete 0..4-fold set) -- any comparison missing either side's 5
    folds is SKIPPED and reported (returned, and printed), never silently
    dropped (requirement: report missing cells).

    Each output row also carries an explicit "task" column (2026-12-08):
    the "comparison" string itself (model/input/sw/f only, matching
    write_input_comparison_csv_nested()'s same string shape) has NO task
    component, so two different tasks sharing the same (model, input, sw,
    f) -- e.g. "wsup" and "fri_vs_frii" both at sw=0.1/f=1/encoder --
    produce IDENTICAL comparison strings. Consumers (e.g.
    plot_forest_seed2_nested.py) must filter on (comparison, metric, task)
    together, never (comparison, metric) alone.

    Nadeau-Bengio n_train/n_test: the constant _mean_n_train_test_final()
    term (see its own docstring for why this is a fixed k-dependent
    constant, not something read per-f from split files).

    Holm correction (2026-12-08, revised): each row carries "family" (one
    of "heads_vs_supervised" or "sw_vs_sw0" -- the two loops below), "sw"
    and "f" (so the Holm-pool filter below doesn't need to regex-parse
    "comparison"), and "p_holm". Per the explicit requirement ("one row
    per distinct hypothesis, on test macro F1 only"), p_holm is computed
    over a RESTRICTED pool within each family, never every row tagged
    with that family name:
      - heads_vs_supervised: metric=="Macro F1" AND sw==0.0 only -- the
        single canonical "SSL baseline (no added supervision) vs
        Supervised" comparison per (task, group, f); sw>0-vs-Supervised
        rows (metric=="Macro F1" too, just a different sw) and every
        per-class-F1 row are still written to paired.csv (nothing here is
        deleted), just excluded from this family's Holm pool -- their
        own p_holm is left blank/NaN.
      - sw_vs_sw0: metric=="Macro F1" only (already sw>0-only by
        construction -- the loop below skips sw==0.0 entirely), AND
        excludes task=="fractions" rows at f==1.0 (2026-12-09): fractions'
        own f=1 cell is byte-for-byte the same underlying run as wsup's
        f=1 cell (both read the identical production classifier run,
        just filed under two task names), so pooling both would silently
        double-count every (model, input, sw) hypothesis at f=1 twice.
        wsup's f=1 rows are kept (wsup has no OTHER f value, so it is the
        single, non-duplicated carrier of the f=1 hypothesis); fractions'
        f=1 rows are still written to paired.csv, just excluded from this
        family's Holm pool, same as every other excluded-but-kept row.
    Expected pool sizes (printed below): heads_vs_supervised ~= sum over
    tasks of (groups present in that task) x (f values present in that
    task); sw_vs_sw0 ~= sum over tasks of (groups) x (sw>0 values
    present) x (f values present), MINUS fractions' own f=1 cells (already
    counted via wsup). "p"/"p_uncorrected"/"p_wilcoxon" are untouched
    (uncorrected for multiplicity, as always)."""
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["task"], r["model"], r.get("input"), r["sw"], r["f"])].append(r)

    out_rows = []
    skipped = []
    n_train_mean, n_test_mean = _mean_n_train_test_final()

    def _add(key_a, key_b, comparison, task, family):
        rows_a, rows_b = by_cell.get(key_a, []), by_cell.get(key_b, [])
        vals_a, vals_b = _ordered_fold_metrics(rows_a), _ordered_fold_metrics(rows_b)
        if vals_a is None or vals_b is None:
            skipped.append((comparison, key_a, len(rows_a), key_b, len(rows_b)))
            return
        sw, f = key_a[3], key_a[4]
        for metric in vals_a[0]:
            diffs = np.array([vals_a[k][metric] - vals_b[k][metric] for k in range(5)])
            row = paired_comparison(diffs, n_train_mean, n_test_mean, comparison, metric)
            row["task"] = task
            row["family"] = family
            row["sw"] = sw
            row["f"] = f
            out_rows.append(row)

    non_sup_keys = sorted(
        (k for k in by_cell if k[1] != "supervised" and k[3] is not None and k[4] is not None),
        key=lambda k: (k[0], k[1], k[2] or "", k[3], k[4]),
    )

    for task, model, input_, sw, f in non_sup_keys:
        sup_task = "fractions" if task == "wsup" else task
        sup_key = (sup_task, "supervised", None, None, f)
        comparison = f"{MODEL_DISPLAY[model]} ({input_}, sw={sw:g}, f={f:g}) vs Supervised"
        _add((task, model, input_, sw, f), sup_key, comparison, task, "heads_vs_supervised")

    for task, model, input_, sw, f in non_sup_keys:
        if sw == 0.0:
            continue
        sw0_key = (task, model, input_, 0.0, f)
        comparison = f"{MODEL_DISPLAY[model]} ({input_}, f={f:g}): sw={sw:g} vs sw=0"
        _add((task, model, input_, sw, f), sw0_key, comparison, task, "sw_vs_sw0")

    def _holm_pool(family):
        return [i for i, r in enumerate(out_rows)
                if r["family"] == family and r["metric"] == "Macro F1"
                and (family != "heads_vs_supervised" or r["sw"] == 0.0)
                and (family != "sw_vs_sw0" or not (r["task"] == "fractions" and r["f"] == 1.0))]

    print("\nHolm family sizes (one row per distinct hypothesis, test macro F1 only):")
    for family in ("heads_vs_supervised", "sw_vs_sw0"):
        idx = _holm_pool(family)
        print(f"  {family}: {len(idx)}")
        if not idx:
            continue
        holm_p = holm_correction([out_rows[i]["p"] for i in idx])
        for i, hp in zip(idx, holm_p):
            out_rows[i]["p_holm"] = float(hp)

    if skipped:
        print(f"\n{len(skipped)} paired comparison(s) skipped (incomplete fold data, need 5 each):")
        for comparison, key_a, n_a, key_b, n_b in skipped:
            print(f"  {comparison}: {key_a}={n_a} folds, {key_b}={n_b} folds")

    fieldnames = ["task", "family", "sw", "f", "comparison", "metric", "mean_diff", "ci_lo",
                  "ci_hi", "n_pos", "p_pos", "diffs", "p_uncorrected", "p_wilcoxon", "std_diff",
                  "se_corr", "t", "p", "p_holm", "df"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({fn: (json.dumps(row["diffs"].tolist()) if fn == "diffs" else row.get(fn, ""))
                              for fn in fieldnames})
    return out_rows, skipped


def write_input_comparison_csv_nested(rows, persist_dir, path):
    """Nested-layout sibling of write_input_comparison_csv() (2026-12-08,
    previously missing entirely -- main_nested() never called an
    equivalent). Same two row kinds (row_type "per_input"/"paired") and
    same statistics (_fold_interval()'s mean+68%-interval; Appendix-B
    paired_comparison() on Macro F1 for projection vs encoder), but
    GENERAL over every (task, model, sw, f) cell actually present --
    unlike v2's one fixed (task="wsup", f=1, sw in {0.0, 0.1}) cell --
    because nested already carries both encoder AND projection as
    parallel groups for every cell (see module docstring), not one input
    pre-selected per head. Supervised is excluded (no --input axis).
    Each row also carries an explicit "task" and "f" column (v2's version
    has neither as a real axis, since both were fixed constants there).

    n_train/n_test use the constant _mean_n_train_test_final() term (see
    its docstring). Each "paired" row also carries "family" (constant
    "encoder_vs_projection"), and "p_holm" -- the Holm-corrected NB p,
    computed over the RESTRICTED pool sw==0.0 AND f==1.0 only (one row
    per distinct hypothesis -- metric is always "Macro F1" here already,
    so no further metric filter is needed, unlike paired.csv). Rows
    outside that canonical point are still written (nothing deleted),
    just left with a blank/NaN p_holm."""
    by_cell = defaultdict(list)
    for r in rows:
        if r["model"] == "supervised" or r.get("input") not in INPUT_VALUES:
            continue
        by_cell[(r["task"], r["model"], r["sw"], r["f"], r["input"])].append(r)

    cells = sorted({key[:4] for key in by_cell})

    out_rows = []

    # ── per-input mean + 68% interval, 7 metrics ────────────────────────────
    for task, model, sw, f in cells:
        for input_value in INPUT_VALUES:
            cell_rows = by_cell.get((task, model, sw, f, input_value), [])
            if not cell_rows:
                continue
            if len(cell_rows) != 5:
                print(f"WARNING: task={task} model={model} sw={sw} f={f} input={input_value} "
                      f"has n_folds={len(cell_rows)} (expected 5)")
            for metric in MEAN_STD_METRICS:
                vals = np.array([r[metric] for r in cell_rows], dtype=np.float64)
                vals = vals[~np.isnan(vals)]
                if len(vals) == 0:
                    continue
                mean, lo, hi = _fold_interval(vals)
                out_rows.append({
                    "row_type": "per_input", "task": task, "model": model, "sw": sw, "f": f,
                    "input": input_value, "metric": metric,
                    "mean": mean, "lo": lo, "hi": hi, "n_folds": len(vals),
                })

    # ── paired stats: projection vs encoder, Macro F1, per (task, model, sw, f) ──
    for task, model, sw, f in cells:
        vals_proj = _ordered_single_metric(by_cell.get((task, model, sw, f, "projection"), []),
                                            "test_macro_f1")
        vals_enc = _ordered_single_metric(by_cell.get((task, model, sw, f, "encoder"), []),
                                           "test_macro_f1")
        comparison = f"{MODEL_DISPLAY[model]} (sw={sw:g}, f={f:g}): projection vs encoder"
        if vals_proj is None or vals_enc is None:
            print(f"WARNING: [{task}] {comparison}: skipped -- incomplete fold data")
            continue
        n_train_mean, n_test_mean = _mean_n_train_test_final()
        diffs = np.array(vals_proj) - np.array(vals_enc)
        paired_row = paired_comparison(diffs, n_train_mean, n_test_mean, comparison, "Macro F1")
        paired_row["family"] = "encoder_vs_projection"
        out_rows.append({"row_type": "paired", "task": task, "model": model, "sw": sw, "f": f,
                          **paired_row})

    # Holm pool: one row per distinct hypothesis -- the canonical sw=0,
    # f=1 comparison point only (metric is always "Macro F1" here).
    holm_idx = [i for i, r in enumerate(out_rows)
                if r["row_type"] == "paired" and r["sw"] == 0.0 and r["f"] == 1.0]
    print(f"\nHolm family size (encoder_vs_projection, sw=0/f=1 only): {len(holm_idx)}")
    if holm_idx:
        holm_p = holm_correction([out_rows[i]["p"] for i in holm_idx])
        for i, hp in zip(holm_idx, holm_p):
            out_rows[i]["p_holm"] = float(hp)

    fieldnames = ["row_type", "task", "model", "sw", "f", "input", "metric", "mean", "lo", "hi",
                  "n_folds", "comparison", "family", "mean_diff", "ci_lo", "ci_hi", "n_pos",
                  "p_pos", "diffs", "p_uncorrected", "p_wilcoxon", "std_diff", "se_corr", "t",
                  "p", "p_holm", "df"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({fn: (json.dumps(row["diffs"].tolist()) if fn == "diffs" and "diffs" in row
                                   else row.get(fn, ""))
                              for fn in fieldnames})
    return out_rows


def write_tables_nested(means_rows, summary_dir):
    """One table_nested_<task>.tex per task found in means_rows: plain
    (model, input, sw, f, n_folds, Accuracy, F1) rows, not the bolded-
    best-column v2 convention of write_table_seed2_selected() -- "best"
    isn't well-defined across the heterogeneous sw/f combinations within
    one nested task. n_folds is shown explicitly since <5 means that
    group isn't fully trained yet (see write_means_csv_nested())."""
    by_task = defaultdict(list)
    for r in means_rows:
        by_task[r["task"]].append(r)

    def _cell(mean, std):
        if np.isnan(mean):
            return "--"
        return f"{mean:.3f} $\\pm$ {std:.3f}"

    written = []
    for task, trows in sorted(by_task.items()):
        lines = [
            r"\begin{table*}",
            r"  \centering",
            r"\caption{Nested-CV seed-2 production test results, task="
            rf"\texttt{{{task}}}. Values are mean~$\pm$~std across up to 5 folds "
            r"(see n column); n below 5 means that group is not fully trained yet.}",
            rf"\label{{tab:nested_{task}}}",
            r"  \begin{tabular}{llcccc}",
            r"    \toprule",
            r"    Model & Input & $w_{\rm sup}$ & $f$ & n & Accuracy & F1 \\",
            r"    \midrule",
        ]
        for r in sorted(trows, key=lambda r: (
                MODEL_DISPLAY.get(r["model"], r["model"]), r.get("input") or "",
                r["sw"] if r["sw"] is not None else -1.0, r["f"] if r["f"] is not None else -1.0)):
            sw_cell = f"{r['sw']:g}" if r["sw"] is not None else "--"
            input_cell = r.get("input") or "--"
            acc = _cell(r["test_accuracy_mean"], r["test_accuracy_std"])
            f1 = _cell(r["test_macro_f1_mean"], r["test_macro_f1_std"])
            lines.append(
                f"    {MODEL_DISPLAY.get(r['model'], r['model'])} & {input_cell} & {sw_cell} & "
                f"{r['f']:g} & {r['n_folds']} & {acc} & {f1} \\\\")
        lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]
        out_path = summary_dir / f"table_nested_{task}.tex"
        out_path.write_text("\n".join(lines) + "\n")
        written.append(out_path)
    return written


POOLED_HEAD_MODELS = ["linear", "mlp256", "mlp512x256"]
POOLED_INPUTS = ["encoder", "projection"]
# fractions excluded: its f=1 cell is byte-for-byte the same run as wsup's
# f=1 cell (same reason write_paired_csv_nested()'s sw_vs_sw0 Holm pool
# excludes it) -- pooling both here would silently double-weight every
# (model, input) pair at f=1.
POOLED_TASKS_F1 = ["wsup", "fri_vs_frii", "multilabel"]


def _pooled_sup_task(task):
    """Supervised has no "wsup" task of its own -- its f=1 cell lives
    under task="fractions" (same convention as write_paired_csv_nested()
    and write_table_seed2_selected()). fri_vs_frii/multilabel both have
    their own genuine Supervised row under that same task name."""
    return "fractions" if task == "wsup" else task


def write_pooled_tests_csv(rows, path):
    """Two EXPLORATORY, POST HOC pooled sensitivity tests (2026-12-09) --
    NOT part of the per-(task,model,input,sw,f) Holm families in
    write_paired_csv_nested(); not Holm-corrected; not pre-registered.
    Averages PER FOLD FIRST (over heads x inputs x tasks, f=1), THEN runs
    ONE Nadeau-Bengio test on the resulting 5 fold-level pooled values --
    this is a fundamentally different (coarser, single-hypothesis) test
    than anything in paired.csv, not a re-aggregation of it. See
    claude/handover-nested-cv.md for why this is flagged post hoc (the
    decision to pool this specific set of axes was made AFTER seeing the
    per-cell results, not planned in advance).

    Rows:
      sw0.1_vs_sw0: per fold, mean over {linear,mlp256,mlp512x256} x
        {encoder,projection} x {wsup,fri_vs_frii,multilabel} of
        (sw=0.1 - sw=0) test_macro_f1 at f=1 -> 5 fold values -> one NB test.
      heads_vs_supervised_sw0: same pooling axes, of (sw=0 head) -
        Supervised test_macro_f1 at f=1 -> 5 fold values -> one NB test.
    """
    n_train_mean, n_test_mean = _mean_n_train_test_final()

    head_f1 = {}  # (task, model, input, sw) -> {fold: test_macro_f1}
    sup_f1 = {}   # task -> {fold: test_macro_f1}
    for r in rows:
        if r["f"] != 1.0:
            continue
        if r["model"] == "supervised":
            if r["task"] in {_pooled_sup_task(t) for t in POOLED_TASKS_F1}:
                sup_f1.setdefault(r["task"], {})[r["fold"]] = r["test_macro_f1"]
        elif (r["task"] in POOLED_TASKS_F1 and r["model"] in POOLED_HEAD_MODELS
              and r.get("input") in POOLED_INPUTS):
            head_f1.setdefault((r["task"], r["model"], r["input"], r["sw"]), {})[r["fold"]] = r["test_macro_f1"]

    def _pooled_per_fold(diff_fn):
        per_fold = []
        for fold in range(5):
            vals = [v for v in (diff_fn(task, model, input_, fold)
                                 for task in POOLED_TASKS_F1
                                 for model in POOLED_HEAD_MODELS
                                 for input_ in POOLED_INPUTS)
                     if v is not None]
            if len(vals) != len(POOLED_TASKS_F1) * len(POOLED_HEAD_MODELS) * len(POOLED_INPUTS):
                print(f"WARNING: pooled test fold={fold}: expected "
                      f"{len(POOLED_TASKS_F1) * len(POOLED_HEAD_MODELS) * len(POOLED_INPUTS)} "
                      f"(task,model,input) values, got {len(vals)} -- some cell missing.")
            per_fold.append(float(np.mean(vals)) if vals else float("nan"))
        return per_fold

    def _sw_diff(task, model, input_, fold):
        a = head_f1.get((task, model, input_, 0.1), {}).get(fold)
        b = head_f1.get((task, model, input_, 0.0), {}).get(fold)
        return None if (a is None or b is None) else a - b

    def _sup_diff(task, model, input_, fold):
        a = head_f1.get((task, model, input_, 0.0), {}).get(fold)
        b = sup_f1.get(_pooled_sup_task(task), {}).get(fold)
        return None if (a is None or b is None) else a - b

    out_rows = []
    for comparison, diff_fn in (
        ("pooled (heads x inputs x {wsup,fri_vs_frii,multilabel}, f=1): sw=0.1 vs sw=0", _sw_diff),
        ("pooled (heads x inputs x {wsup,fri_vs_frii,multilabel}, f=1): sw=0 vs Supervised", _sup_diff),
    ):
        diffs = np.array(_pooled_per_fold(diff_fn))
        row = paired_comparison(diffs, n_train_mean, n_test_mean, comparison, "Macro F1")
        out_rows.append(row)

    fieldnames = ["comparison", "metric", "mean_diff", "ci_lo", "ci_hi", "n_pos", "p_pos",
                  "diffs", "p_uncorrected", "p_wilcoxon", "std_diff", "se_corr", "t", "p", "df"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({fn: (json.dumps(row["diffs"].tolist()) if fn == "diffs" else row.get(fn, ""))
                              for fn in fieldnames})
    return out_rows


def main_nested(persist_dir, prod_root, summary_dir):
    print("=" * 70)
    print("NESTED LAYOUT completion check (reusing check_nested_production.py)")
    print("=" * 70)
    completion = cnp.check_completion(prod_root)
    cnp.print_completion(completion)
    total_expected = sum(completion[c]["n_expected"] for c in completion)
    total_completed = sum(completion[c]["n_completed"] for c in completion)
    print(f"\n{total_completed}/{total_expected} total cells complete across heads+supervised+knn_rf.")

    rows = load_rows_nested(prod_root, persist_dir)
    if not rows:
        sys.exit(f"ERROR: no test_metrics.json found under {prod_root}.")
    print(f"\nFound {len(rows)} (task, model, input, sw, f, fold) result rows.")

    problems = check_backbone_consistency_nested(rows)
    if problems:
        print(f"\nERROR: {len(problems)} run(s) failed the nested backbone check:")
        for r, reason in problems:
            print(f"  [{r['task']}/{r['model']}/input={r['input']}/sw={r['sw']}/f={r['f']}/"
                  f"fold={r['fold']}] {reason}  (run_dir={r['run_dir']})")
        sys.exit(f"\n{len(problems)} backbone problem(s) found -- fix before summarising "
                  "(every sw>0 row must read a _labelfix backbone; every row's backbone "
                  "must be pretrained at exactly that row's own (sw, f)).")
    print("Backbone consistency check passed for all rows (sw/f match + "
          "every sw>0 row reads a _labelfix backbone).")

    write_long_csv(rows, summary_dir / "long.csv")
    print(f"Wrote {summary_dir / 'long.csv'}")

    means_rows = write_means_csv_nested(rows, summary_dir / "means.csv")
    print(f"Wrote {summary_dir / 'means.csv'}")

    paired_rows, skipped = write_paired_csv_nested(rows, persist_dir, summary_dir / "paired.csv")
    print(f"Wrote {summary_dir / 'paired.csv'} ({len(paired_rows)} rows, "
          f"{len(skipped)} comparison(s) skipped)")

    input_comparison_rows = write_input_comparison_csv_nested(
        rows, persist_dir, summary_dir / "input_comparison.csv")
    print(f"Wrote {summary_dir / 'input_comparison.csv'} ({len(input_comparison_rows)} rows)")

    tex_paths = write_tables_nested(means_rows, summary_dir)
    for p in tex_paths:
        print(f"Wrote {p}")

    pooled_rows = write_pooled_tests_csv(rows, summary_dir / "pooled_tests.csv")
    print(f"Wrote {summary_dir / 'pooled_tests.csv'} ({len(pooled_rows)} rows) -- "
          "EXPLORATORY/post hoc, see module docstring of write_pooled_tests_csv().")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-dir", default="production_seed2",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory to "
                          "summarise, e.g. 'production_seed2_v2' or "
                          "'production_nested_seed2' (with --layout nested).")
    ap.add_argument("--layout", choices=["v2", "nested"], default="v2",
                     help="'nested' summarises outputs/production_nested_seed2/'s "
                          "different directory shape via main_nested() -- see module "
                          "docstring's --layout section. Does not imply --prod-dir; "
                          "pass both explicitly.")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set.")
    persist_dir = Path(persist_dir)
    prod_root = persist_dir / "outputs" / args.prod_dir
    summary_dir = prod_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    if args.layout == "nested":
        main_nested(persist_dir, prod_root, summary_dir)
        return

    rows = load_rows(prod_root, persist_dir)
    if not rows:
        sys.exit(f"ERROR: no test_metrics.json found under {prod_root} "
                  "(outside _smoke*/ dirs).")
    print(f"Found {len(rows)} (task, model, sw, f, fold) result rows.")

    # Backbone/(task, sw, f) consistency check -- over the FULL, unfiltered
    # `rows` (every model including knn/rf, every task, both inputs), not
    # just the main-output subset -- see check_backbone_consistency()'s
    # docstring for what this catches and why.
    backbone_problems = check_backbone_consistency(rows)
    if backbone_problems:
        print(f"\nERROR: {len(backbone_problems)} run(s) have a backbone/(task, sw, f) mismatch:")
        for r, reason in backbone_problems:
            print(f"  [{r['task']}/{r['model']}/sw={r['sw']}/f={r['f']}/fold={r['fold']}/"
                  f"input={r['input']}] {reason}  (run_dir={r['run_dir']})")
        sys.exit(f"\n{len(backbone_problems)} backbone mismatch(es) found -- fix or quarantine "
                  "these runs before summarising (see outputs/production_seed2_v2/"
                  "_invalid_wrong_backbone/README.txt for the first instance of this bug).")
    print("Backbone/(task, sw, f) consistency check passed for all rows.")

    # Every output except input_comparison.csv must use ONLY each head's
    # selected (encoder) input (outputs/grids_seed1_v2/selection_main.json).
    # Each head's NON-selected (appendix, projection) input lives at a
    # DIFFERENT path depending on the head: for mlp256 (whose old main
    # selection was already encoder) it's the sw<sw>_f<f>_input-projection/
    # runs from jobs/sbatch_prod_heads_input_seed2_v2.sh; for linear/
    # mlp512x256 (old main selection: projection) it's the PLAIN
    # sw<sw>_f<f>/ path itself -- their encoder (now-main) runs are the
    # ones under sw<sw>_f<f>_input-encoder/, from
    # jobs/sbatch_prod_heads_input_seed2_v2.sh +
    # jobs/sbatch_prod_heads_encoder_seed2_v2.sh. Either way, the filter
    # below (via "input" read from each run's own config.json, not the
    # directory suffix) keeps the appendix-input runs out of means.csv/
    # paired.csv/table_seed2_selected.tex (and the figures reading them).
    # KNN/RF
    # (jobs/sbatch_prod_knn_rf_seed2_v2.sh, both inputs, no single "selected"
    # one ever reused here) are excluded from these same outputs entirely --
    # a plain model-name allowlist, not an input filter -- so means.csv/
    # paired.csv/long.csv/table_seed2_selected.tex stay exactly scoped to
    # the three heads and Supervised, unchanged by the KNN/RF addition.
    # input_comparison.csv is the one place KNN/RF (and both inputs) are
    # wanted -- it reads the full, unfiltered `rows` below.
    MAIN_OUTPUT_MODELS = {"linear", "mlp256", "mlp512x256", "supervised"}
    selected_inputs = _load_selected_inputs(persist_dir)
    main_rows = [r for r in rows
                 if r["model"] in MAIN_OUTPUT_MODELS
                 and (r["model"] not in selected_inputs
                      or r.get("input") == selected_inputs[r["model"]])]
    print(f"Restricting to {sorted(MAIN_OUTPUT_MODELS)} at each head's selected input "
          f"{selected_inputs} for all outputs except input_comparison.csv: "
          f"{len(main_rows)}/{len(rows)} rows.")

    write_long_csv(main_rows, summary_dir / "long.csv")
    print(f"Wrote {summary_dir / 'long.csv'}")

    means_rows = write_means_csv(main_rows, summary_dir / "means.csv")
    print(f"Wrote {summary_dir / 'means.csv'}")

    write_paired_csv(main_rows, persist_dir, summary_dir / "paired.csv")
    print(f"Wrote {summary_dir / 'paired.csv'}")

    write_input_comparison_csv(rows, persist_dir, summary_dir / "input_comparison.csv")
    print(f"Wrote {summary_dir / 'input_comparison.csv'}")

    write_table_seed2_selected(means_rows, summary_dir / "table_seed2_selected.tex")
    print(f"Wrote {summary_dir / 'table_seed2_selected.tex'}")


if __name__ == "__main__":
    main()
