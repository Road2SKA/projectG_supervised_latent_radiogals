"""
summarise_grid_seed1.py — summarise the seed-1 head/supervised grid searches
(jobs/sbatch_grid_heads_seed1.sh + jobs/sbatch_grid_supervised_seed1.sh:
scripts/train_head.py and scripts/train_supervised.py output directories).

CPU only: this script never touches a GPU. The one place it builds a model
(to count trainable parameters) constructs it on CPU and never calls .cuda()/
.to(device) — see count_*_params() below.

--grid-dir (default "grids_seed1") selects which $PERSIST_DIR/outputs/<grid-dir>/
tree to summarise — e.g. "grids_seed1_test" for the --eval-test runs, or
"grids_seed1_v2" for the expanded v2 grid (see --seeds below).

--metric {val, test} (default "val") selects which macro F1 the per-group
best/tied/selection step (step 3) operates on. With "test", test_metrics.json
is also required for completeness, and the per-group table/report always
shows val F1 alongside whichever metric was selected on. With the default
"val", test-set files are not required at all and, if absent, this behaves
exactly as before.

--seeds (default "1") is a comma-separated list of the training seeds this
grid was run at. The default, "1", is the ORIGINAL single-seed layout
($PERSIST_DIR/outputs/<grid-dir>/<heads|supervised>/<config>/ directly) and
leaves every existing behaviour, output file and number completely
unchanged. Passing more than one seed (e.g. "1,2,3", for grids_seed1_v2's
432 heads/72 supervised x 3-seed layout,
<grid-dir>/<heads|supervised>/<config>/seed_<s>/ one level deeper) switches
on an entirely separate code path (see run_v2() below): every macro F1 in
every table/CSV becomes a mean $\\pm$ std across the available seeds for
that config, selection (step 3) picks on the MEAN (same 0.01 tie rule), the
tie-break rule gains two more levels after "higher wd" (prefer batch size
256, then prefer scheduler "none"), and the grid itself gains two more axes
(batch size, LR scheduler) plus a wider lr set. Completeness (step 1) is
also relaxed for --seeds: a config with 1 or 2 (not 0) of its seeds missing
is WARNED about, not a hard stop — a long multi-seed sweep is expected to be
summarised mid-flight. A seed directory that exists but is itself
incomplete (crashed mid-training) is still a hard stop, same as v1.

In the v2 (--seeds with >1 value) path, GROUP_ORDER also includes "KNN" and
"RF" (scripts/train_knn_rf.py, jobs/sbatch_grid_knn_rf_seed1_v2.sh) --
sklearn KNeighborsClassifier/RandomForestClassifier on the same frozen BYOL
embeddings, config dirs living under the SAME grids_seed1_v2/heads/ root as
the torch heads (scan_grid_v2() is called on heads_dir with their own
expected-names lists in run_v2()). Neither sweeps aug/lr/wd/batch/scheduler
(not applicable to either classifier); build_row_v2()'s "knn"/"rf" source
branches give every KNN/RF config a constant trainable_params=0 so the
"fewest trainable params" tie-break step is always a no-op tie within those
groups, falling through to the next tie-break level, same selection rule as
every other group.

Steps:
  1. Enumerate the expected 108 heads + 18 supervised config names (mirroring
     the naming in the two sbatch scripts), check every one of them has a
     complete (config.json + val_metrics.json, plus test_metrics.json if
     --metric test) output dir — directories named "<...>_inert" are ignored
     entirely (a convention for configs someone has manually excluded from
     the live grid without deleting them). Stops with a non-zero exit if
     anything is missing or incomplete.
  2. Builds one combined table across both grids.
  3. Per model group (linear head / MLP 256 / MLP 512x256 / Supervised),
     finds the best macro F1 (on --metric), the configs tied with it (within
     0.01), and picks one via the tie-break rule (fewest trainable params,
     then aug=off, then higher wd).
  4. Writes grid_summary.csv, selection.json, table_selected.tex and
     table_tied.tex to $PERSIST_DIR/outputs/<grid-dir>/.
  5. Writes grid_full.csv (grid_summary.csv rows plus a "status" column:
     selected / tied / -) and one table_full_<model>.tex per model group
     (linear, mlp256, mlp512x256, supervised) — a longtable listing every
     grid configuration for that model, sorted by the --metric macro F1
     descending, with the selected row bolded and all tied rows (within
     0.01 of the best, including the selected one) marked with $^\dagger$
     after the test F1.
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

# Reuse the EXACT model-construction functions used at training time, rather
# than re-deriving the architectures by hand — this is the only way
# "trainable params" below is guaranteed to match what AdamW actually
# optimised, with zero risk of drifting out of sync if those scripts change.
# Both modules are safe to import: all argparse/device/training code lives
# inside their main(), guarded by `if __name__ == "__main__"`, so importing
# them only defines functions/constants.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_head import build_head                      # noqa: E402
from train_supervised import build_model as build_supervised_model  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.display_names import DISPLAY_NAMES          # noqa: E402

# ── grid definitions (MUST stay in sync with the two sbatch scripts) ────────
# jobs/sbatch_grid_heads_seed1.sh
HEADS_HIDDEN_TAGS = ["lin", "h256", "h512-256"]  # "" -> lin, "256" -> h256, "512,256" -> h512-256
HEADS_INPUTS = ["encoder", "projection"]
HEADS_AUGS = ["off", "quart_ext_nonoise"]
HEADS_LRS = ["1e-1", "1e-3", "1e-5"]
HEADS_WDS = ["0", "1e-2", "1e-1"]  # expected wd set per this task
N_HEADS_EXPECTED = 108

# jobs/sbatch_grid_supervised_seed1.sh
SUP_AUGS = ["off", "quart_ext_nonoise"]
SUP_LRS = ["1e-1", "1e-3", "1e-5"]
SUP_WDS = ["0", "1e-2", "1e-1"]
N_SUP_EXPECTED = 18

# ── v2 grid definitions (--seeds with >1 value; MUST stay in sync with
#    jobs/sbatch_grid_heads_seed1_v2.sh / jobs/sbatch_grid_supervised_seed1_v2.sh
#    / scripts/reuse_seed1_runs.py). aug/wd/input/hidden axes are UNCHANGED
#    from v1 (HEADS_AUGS/SUP_AUGS, HEADS_WDS/SUP_WDS, HEADS_INPUTS,
#    HEADS_HIDDEN_TAGS above are reused as-is); only lr changes value, and
#    batch size + LR scheduler are new axes on top. ─────────────────────────
LRS_V2 = ["3e-4", "1e-3", "3e-3"]
BATCHES_V2 = ["64", "256"]
SCHEDULERS_V2 = ["none", "plateau"]
N_HEADS_EXPECTED_V2 = 432   # 3 hidden x 2 input x 2 aug x 3 lr x 3 wd x 2 batch x 2 scheduler
N_SUP_EXPECTED_V2 = 72      # 2 aug x 3 lr x 3 wd x 2 batch x 2 scheduler

# KNN/RF grid (scripts/train_knn_rf.py; MUST stay in sync with
# jobs/sbatch_grid_knn_rf_seed1_v2.sh). Both live under grids_seed1_v2/heads/
# alongside the torch-head configs above (scan_grid_v2() is called on
# heads_dir with their own expected-names lists in run_v2() -- see there).
# No aug/lr/wd/batch/scheduler axes (neither classifier uses them).
KNN_KS = ["5", "10", "20", "50"]
KNN_WEIGHTS_V2 = ["uniform", "distance"]
N_KNN_EXPECTED_V2 = 16      # 2 input x 4 k x 2 weights

RF_N_ESTIMATORS_V2 = ["200", "500"]
RF_MAX_DEPTHS_V2 = ["none", "20"]
RF_MIN_SAMPLES_LEAFS_V2 = ["1", "5"]
N_RF_EXPECTED_V2 = 16       # 2 input x 2 n_estimators x 2 max_depth x 2 min_samples_leaf

# Model-group labels, in the order the task lists them.
GROUP_ORDER = ["linear head", "MLP 256", "MLP 512x256", "KNN", "RF", "Supervised"]

TIE_TOLERANCE = 0.01  # "within 0.01" of the group's best macro F1

# ── LaTeX table display mappings ────────────────────────────────────────────
# GROUP_FILE_TAG doubles as the GROUP_ORDER -> DISPLAY_NAMES key map: every
# group's file-tag ("linear", "mlp256", ...) is exactly its DISPLAY_NAMES
# key too, so GROUP_DISPLAY below is derived from DISPLAY_NAMES rather than
# hand-duplicating label text here.
GROUP_FILE_TAG = {
    "linear head": "linear",
    "MLP 256": "mlp256",
    "MLP 512x256": "mlp512x256",
    "KNN": "knn",
    "RF": "rf",
    "Supervised": "supervised",
}
GROUP_DISPLAY = {g: DISPLAY_NAMES[GROUP_FILE_TAG[g]] for g in GROUP_ORDER}
INPUT_DISPLAY = {"encoder": "Encoder", "projection": "Projection", "": "Images"}
# Model names as they should read in table_full_<model>.tex's caption —
# distinct from GROUP_DISPLAY (used for the Model column in table_selected/
# table_tied) solely because "Supervised"/"KNN"/"RF" there read better
# spelled out in prose ("Supervised classifier", "Random Forest
# classifier"); linear/mlp256/mlp512x256 reuse the same plain names as
# GROUP_DISPLAY.
CAPTION_MODEL_NAME = {
    "linear head": GROUP_DISPLAY["linear head"],
    "MLP 256": GROUP_DISPLAY["MLP 256"],
    "MLP 512x256": GROUP_DISPLAY["MLP 512x256"],
    "KNN": "KNN classifier",
    "RF": "Random Forest classifier",
    "Supervised": "Supervised classifier",
}


def fmt_pow10(x):
    """0 -> "0"; otherwise "$10^{k}$" for x == 10**k (our lr/wd grids are
    all exact powers of ten, so round(log10(x)) recovers k exactly modulo
    float noise)."""
    if x == 0:
        return "0"
    k = round(math.log10(x))
    return f"$10^{{{k}}}$"


def fmt_params(n):
    """Thin-space ("\\,") thousands separator, e.g. 329221 -> "329\\,221"."""
    return f"{n:,}".replace(",", r"\,")


def fmt_sci(x):
    """Like fmt_pow10, but for the v2 lr grid, whose values are NOT all
    exact powers of ten (3e-4, 3e-3): "0" for 0; "$10^{k}$" for an exact
    power of ten; otherwise "$m\\times10^{k}$" for x == m * 10**k, 1 < m < 10.
    Uses Python's own "%.0e" formatting (not log10/round) to get the
    mantissa/exponent split, since that's immune to the float noise log10
    would introduce for non-power-of-ten values."""
    if x == 0:
        return "0"
    mantissa_str, exp_str = f"{x:.0e}".split("e")
    m, k = int(mantissa_str), int(exp_str)
    if m == 1:
        return f"$10^{{{k}}}$"
    return f"${m}\\times10^{{{k}}}$"


def _bold_cell(c):
    """Bold one table_full_<model>.tex cell for the selected row. A cell
    that is PURELY inline math (e.g. "$10^{-3}$" from fmt_pow10) becomes
    "$\\mathbf{10^{-3}}$" so the exponent itself renders bold; anything else
    (plain text, or text with a trailing $^\\dagger$ dagger) is wrapped in
    \\textbf{...} as usual."""
    if c.startswith("$") and c.endswith("$") and c.count("$") == 2:
        return f"$\\mathbf{{{c[1:-1]}}}$"
    return rf"\textbf{{{c}}}"


# ── table captions, given verbatim for --metric test; for --metric val the
#    two metric-specific phrases are substituted (see caption_for()) ────────
_CAPTION_SELECTED = r"""\caption{Selected configuration per model. All configurations were trained on
  the training split of data seed~1 at $w_{\rm sup}=0$, with early stopping on
  its validation split, and compared on its test split. Configurations within
  0.01 of the best test macro-F$_1$ (``Best'') count as tied (``Tied''); among
  these we select the one with the fewest trainable parameters, then without
  augmentation, then with the larger weight decay. Aug.: training augmentation
  without Gaussian noise. Grid: augmentation $\times$ lr $\{10^{-1},10^{-3},
  10^{-5}\}$ $\times$ wd $\{0,10^{-2},10^{-1}\}$, and input
  $\{$encoder, projection$\}$ for the heads.}
\label{tab:grid_seed1_selected}"""

_CAPTION_TIED = r"""\caption{All configurations within 0.01 of the best test macro-F$_1$ per model
  (data seed~1). The selected configuration is marked with $\dagger$.}
\label{tab:grid_seed1_tied}"""


def caption_for(which, metric):
    """which: "selected" or "tied". metric: "val" or "test". The captions
    above are given verbatim for metric == "test"; for "val" we substitute
    the metric name and (for "selected" only) which split the comparison was
    done on, per the exact substitution rule specified alongside the
    captions."""
    text = _CAPTION_SELECTED if which == "selected" else _CAPTION_TIED
    if metric == "val":
        text = text.replace("test macro-F$_1$", "validation macro-F$_1$")
        text = text.replace("compared on its test split", "compared on its validation split")
    return text


def caption_for_full(group, metric):
    """Caption for table_full_<model>.tex — same metric-name substitution
    convention as caption_for() above ("test macro-F$_1$" <-> "validation
    macro-F$_1$" depending on which metric the sort/selection used)."""
    metric_name = "test macro-F$_1$" if metric == "test" else "validation macro-F$_1$"
    return (
        rf"\caption{{All hyperparameter configurations for the {CAPTION_MODEL_NAME[group]} on "
        rf"data seed~1, sorted by {metric_name}. The selected configuration is in bold; "
        r"$^\dagger$ marks configurations within 0.01 of the best, which count as tied.}"
        f"\n\\label{{tab:grid_full_{GROUP_FILE_TAG[group]}}}"
    )


# ── v2 (--seeds with >1 value) captions: same substitution convention as
#    caption_for()/caption_for_full() above, plus the expanded grid line and
#    an explicit mention of the 3 training seeds / mean $\pm$ std. ─────────
_CAPTION_SELECTED_V2 = r"""\caption{Selected configuration per model, seed-1 v2 grid. Each configuration
  was trained at 3 seeds~$\{1,2,3\}$ (table cells show mean $\pm$ std across
  seeds); otherwise trained on the training split of data seed~1 at
  $w_{\rm sup}=0$, with early stopping on its validation split, and
  compared on its test split. Configurations within 0.01 of the best mean
  test macro-F$_1$ (``Best'') count as tied (``Tied''); among these we
  select the one with the fewest trainable parameters, then without
  augmentation, then with the larger weight decay, then with batch size
  256, then with no LR scheduler. Aug.: training augmentation without
  Gaussian noise. Grid: augmentation $\times$ lr
  $\{3\times10^{-4},10^{-3},3\times10^{-3}\}$ $\times$ wd
  $\{0,10^{-2},10^{-1}\}$ $\times$ batch size $\{64,256\}$ $\times$ LR
  scheduler $\{$none, plateau$\}$, and input $\{$encoder, projection$\}$ for
  the heads.}
\label{tab:grid_seed1_v2_selected}"""

_CAPTION_TIED_V2 = r"""\caption{All configurations within 0.01 of the best mean test macro-F$_1$ per
  model (seed-1 v2 grid; each configuration trained at 3 seeds~$\{1,2,3\}$,
  table cells show mean $\pm$ std across seeds). The selected configuration
  is marked with $\dagger$.}
\label{tab:grid_seed1_v2_tied}"""


def caption_for_v2(which, metric):
    """v2 counterpart of caption_for() above — same "which"/"metric"
    contract, substituting "test macro-F$_1$" -> "validation macro-F$_1$"
    for --metric val."""
    text = _CAPTION_SELECTED_V2 if which == "selected" else _CAPTION_TIED_V2
    if metric == "val":
        text = text.replace("test macro-F$_1$", "validation macro-F$_1$")
        text = text.replace("compared on its test split", "compared on its validation split")
    return text


def caption_for_full_v2(group, metric):
    """v2 counterpart of caption_for_full() above, for table_full_<model>.tex
    -- mentions the 3 training seeds / mean $\\pm$ std explicitly. Label is
    tab:grid_full_v2_<model> (not tab:grid_full_<model>) so the v1 and v2
    tables' labels never collide if both end up in the same document."""
    metric_name = "test macro-F$_1$" if metric == "test" else "validation macro-F$_1$"
    return (
        rf"\caption{{All hyperparameter configurations for the {CAPTION_MODEL_NAME[group]} on "
        rf"data seed~1 (v2 grid), sorted by mean {metric_name} across 3 seeds~$\{{1,2,3\}}$ "
        r"(table cells show mean $\pm$ std across seeds). Selection uses the test split of "
        r"data seed~1, which is not used for any reported result; all results in the paper "
        r"use the independent five-fold partition of data seed~2. The selected configuration "
        r"is in bold; $^\dagger$ marks configurations within 0.01 of the best, which count as tied.}"
        f"\n\\label{{tab:grid_full_v2_{GROUP_FILE_TAG[group]}}}"
    )


def expected_heads_names():
    """All 108 expected heads config-dir names, exactly as
    jobs/sbatch_grid_heads_seed1.sh constructs NAME."""
    names = []
    for htag in HEADS_HIDDEN_TAGS:
        for inp in HEADS_INPUTS:
            for aug in HEADS_AUGS:
                for lr in HEADS_LRS:
                    for wd in HEADS_WDS:
                        names.append(f"{htag}_{inp}_{aug}_lr{lr}_wd{wd}")
    return names


def expected_supervised_names():
    """All 18 expected supervised config-dir names, exactly as
    jobs/sbatch_grid_supervised_seed1.sh constructs NAME."""
    names = []
    for aug in SUP_AUGS:
        for lr in SUP_LRS:
            for wd in SUP_WDS:
                names.append(f"{aug}_lr{lr}_wd{wd}")
    return names


def expected_heads_names_v2():
    """All 432 expected v2 heads config (not seed) names, exactly as
    jobs/sbatch_grid_heads_seed1_v2.sh constructs NAME -- iteration order
    doesn't need to match that script's (it only matters there for even
    array-task slicing), just the resulting set of names."""
    names = []
    for htag in HEADS_HIDDEN_TAGS:
        for inp in HEADS_INPUTS:
            for aug in HEADS_AUGS:
                for lr in LRS_V2:
                    for wd in HEADS_WDS:
                        for batch in BATCHES_V2:
                            for scheduler in SCHEDULERS_V2:
                                names.append(
                                    f"{htag}_{inp}_{aug}_lr{lr}_wd{wd}_bs{batch}_sch{scheduler}"
                                )
    return names


def expected_supervised_names_v2():
    """All 72 expected v2 supervised config (not seed) names, exactly as
    jobs/sbatch_grid_supervised_seed1_v2.sh constructs NAME."""
    names = []
    for aug in SUP_AUGS:
        for lr in LRS_V2:
            for wd in SUP_WDS:
                for batch in BATCHES_V2:
                    for scheduler in SCHEDULERS_V2:
                        names.append(f"{aug}_lr{lr}_wd{wd}_bs{batch}_sch{scheduler}")
    return names


def expected_knn_names_v2():
    """All 16 expected v2 KNN config (not seed) names, exactly as
    jobs/sbatch_grid_knn_rf_seed1_v2.sh constructs NAME. These live under
    grids_seed1_v2/heads/ alongside the torch-head config dirs above."""
    names = []
    for inp in HEADS_INPUTS:
        for k in KNN_KS:
            for weights in KNN_WEIGHTS_V2:
                names.append(f"knn_{inp}_k{k}_w{weights}")
    return names


def expected_rf_names_v2():
    """All 16 expected v2 RF config (not seed) names, exactly as
    jobs/sbatch_grid_knn_rf_seed1_v2.sh constructs NAME. These live under
    grids_seed1_v2/heads/ alongside the torch-head config dirs above."""
    names = []
    for inp in HEADS_INPUTS:
        for n_est in RF_N_ESTIMATORS_V2:
            for max_depth in RF_MAX_DEPTHS_V2:
                for min_leaf in RF_MIN_SAMPLES_LEAFS_V2:
                    names.append(f"rf_{inp}_n{n_est}_d{max_depth}_l{min_leaf}")
    return names


# ── trainable-parameter counting (cached — architectures repeat across the
#    grid, no need to rebuild/re-count the same one 108 times) ──────────────
_head_param_cache = {}
_supervised_param_count = {}


def count_head_params(in_dim, hidden_sizes, n_classes):
    key = (in_dim, tuple(hidden_sizes), n_classes)
    if key not in _head_param_cache:
        model = build_head(in_dim, list(hidden_sizes), n_classes)
        _head_param_cache[key] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return _head_param_cache[key]


def count_supervised_params(n_classes):
    if n_classes not in _supervised_param_count:
        model = build_supervised_model(n_classes)  # CPU-only: no .to(device) call here or in build_model
        _supervised_param_count[n_classes] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
    return _supervised_param_count[n_classes]


# ── scan one grid directory against its expected name list ─────────────────
def scan_grid(grid_dir, expected_names, require_test):
    """Returns (rows_raw, missing, incomplete).

    rows_raw: list of (name, config_dict, metrics_dict, test_metrics_dict_or_None)
              for complete configs.
    missing: expected names with no directory at all (and not "..._inert").
    incomplete: directory exists but config.json and/or val_metrics.json is missing
                (e.g. an interrupted run — see jobs/sbatch_grid_*_seed1.sh's
                skip-if-val_metrics.json-exists / rerun-with---overwrite logic),
                or (only when require_test) test_metrics.json is missing.

    test_metrics.json is loaded whenever present regardless of require_test
    (best-effort enrichment for --metric val too), but only ENFORCED — i.e.
    its absence counts as "incomplete" — when require_test is True (--metric test).
    """
    present = {}
    if grid_dir.is_dir():
        for d in grid_dir.iterdir():
            if d.is_dir() and not d.name.endswith("_inert"):
                present[d.name] = d

    rows_raw, missing, incomplete = [], [], []
    for name in expected_names:
        d = present.get(name)
        if d is None:
            missing.append(name)
            continue
        cfg_path, met_path = d / "config.json", d / "val_metrics.json"
        if not cfg_path.exists() or not met_path.exists():
            incomplete.append(name)
            continue
        test_met_path = d / "test_metrics.json"
        if require_test and not test_met_path.exists():
            incomplete.append(name)
            continue
        with open(cfg_path) as f:
            config = json.load(f)
        with open(met_path) as f:
            metrics = json.load(f)
        test_metrics = None
        if test_met_path.exists():
            with open(test_met_path) as f:
                test_metrics = json.load(f)
        rows_raw.append((name, config, metrics, test_metrics))
    return rows_raw, missing, incomplete


# ── v2: scan one grid directory's <config>/seed_<s>/ layout ────────────────
def scan_grid_v2(grid_dir, expected_names, seeds, require_test):
    """v2 counterpart of scan_grid(): each expected `name` is a
    (hyperparameter-only) config directory containing one seed_<s>/ subdir
    per seed in `seeds`, rather than itself being a complete run.

    Returns (rows_raw, seed_warnings, hard_incomplete):
      rows_raw: list of (name, representative_config, seed_records) for
                every name with >=1 present, COMPLETE seed, where
                seed_records is a list of (seed, config, metrics,
                test_metrics) -- 1..len(seeds) entries.
      seed_warnings: (name, n_present, n_expected) for every name with
                fewer than len(seeds) present seeds, INCLUDING n_present==0
                -- NOT fatal (a long multi-seed sweep is expected to be
                summarised mid-flight; see module docstring).
      hard_incomplete: (name, seed) pairs where seed_<s>/ EXISTS but is
                missing config.json/val_metrics.json(/test_metrics.json) --
                a crashed/corrupted run, not a "not yet run" one, so IS
                still fatal (mirrors scan_grid()'s "incomplete" bucket).
    """
    rows_raw, seed_warnings, hard_incomplete = [], [], []
    for name in expected_names:
        cfg_dir = grid_dir / name
        seed_records = []
        for s in seeds:
            seed_dir = cfg_dir / f"seed_{s}"
            if not seed_dir.is_dir():
                continue  # not yet run -- not fatal, just counted below
            cfg_path, met_path = seed_dir / "config.json", seed_dir / "val_metrics.json"
            if not cfg_path.exists() or not met_path.exists():
                hard_incomplete.append((name, s))
                continue
            test_met_path = seed_dir / "test_metrics.json"
            if require_test and not test_met_path.exists():
                hard_incomplete.append((name, s))
                continue
            with open(cfg_path) as f:
                config = json.load(f)
            with open(met_path) as f:
                metrics = json.load(f)
            test_metrics = None
            if test_met_path.exists():
                with open(test_met_path) as f:
                    test_metrics = json.load(f)
            seed_records.append((s, config, metrics, test_metrics))

        if len(seed_records) < len(seeds):
            seed_warnings.append((name, len(seed_records), len(seeds)))
        if seed_records:
            rows_raw.append((name, seed_records[0][1], seed_records))

    return rows_raw, seed_warnings, hard_incomplete


# ── turn one (name, config, metrics, test_metrics) into a flat table row ───
def build_row(name, source, config, metrics, test_metrics):
    if source == "heads":
        hidden = config["hidden"]  # "" | "256" | "512,256"
        group = {"": "linear head", "256": "MLP 256", "512,256": "MLP 512x256"}[hidden]
        input_ = config["input"]
        trainable_params = count_head_params(
            config["in_dim"], config["hidden_sizes"], config["n_classes"]
        )
    else:  # "supervised"
        hidden = ""     # not applicable — whole ENB0 network, no separate head architecture choice
        input_ = ""     # not applicable — trains on raw images, not a choice of embedding
        group = "Supervised"
        trainable_params = count_supervised_params(config["n_classes"])

    return {
        "config_name": name,
        "model_group": group,
        "hidden": hidden,
        "input": input_,
        "aug": config["aug"],
        "lr": config["lr"],
        "wd": config["wd"],
        "trainable_params": trainable_params,
        "best_epoch": metrics["best_epoch"],
        "val_macro_f1": metrics["val_macro_f1"],
        "val_accuracy": metrics["val_accuracy"],
        "val_f1_per_class": metrics["val_f1_per_class"],  # list; JSON-encoded in the CSV cell
        # None whenever test_metrics.json doesn't exist (always true for plain
        # --metric val summaries of a grid that was never --eval-test'd).
        "test_macro_f1": test_metrics["test_macro_f1"] if test_metrics else None,
        "test_accuracy": test_metrics["test_accuracy"] if test_metrics else None,
        "test_f1_per_class": test_metrics["test_f1_per_class"] if test_metrics else None,
        "n_test": test_metrics["n_test"] if test_metrics else None,
    }


def _mean_std(values):
    """Sample mean and (sample, ddof=1) std of `values`; std is 0.0 for a
    single value rather than statistics.stdev's ValueError (expected for a
    config whose multi-seed sweep isn't fully done yet -- see
    scan_grid_v2's seed_warnings)."""
    mean = sum(values) / len(values)
    std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return mean, std


# ── v2: turn one (name, representative_config, seed_records) into a row
#    with mean/std macro F1 across seeds instead of single values ──────────
def build_row_v2(name, source, config, seed_records):
    """`config` is any one seed's config.json (hyperparameters are
    seed-independent, so any representative is fine); `seed_records` is
    scan_grid_v2's list of (seed, config, metrics, test_metrics) for that
    config's present, complete seeds (1..3 entries)."""
    if source == "heads":
        hidden = config["hidden"]
        group = {"": "linear head", "256": "MLP 256", "512,256": "MLP 512x256"}[hidden]
        input_ = config["input"]
        trainable_params = count_head_params(
            config["in_dim"], config["hidden_sizes"], config["n_classes"]
        )
    elif source in ("knn", "rf"):
        # Neither has a PyTorch-style trainable-parameter count; 0 for every
        # config in both groups is a deliberate CONSTANT (not a real count)
        # so select_for_group_v2()'s "fewest trainable params" tie-break
        # step is always a tie within a group and falls through to the next
        # tie-break level -- see scripts/train_knn_rf.py's module docstring.
        hidden = ""
        input_ = config["input"]
        group = "KNN" if source == "knn" else "RF"
        trainable_params = 0
    else:  # "supervised"
        hidden = ""
        input_ = ""
        group = "Supervised"
        trainable_params = count_supervised_params(config["n_classes"])

    val_f1s = [metrics["val_macro_f1"] for _, _, metrics, _ in seed_records]
    val_mean, val_std = _mean_std(val_f1s)

    test_f1s = [tm["test_macro_f1"] for _, _, _, tm in seed_records if tm is not None]
    test_mean, test_std = _mean_std(test_f1s) if test_f1s else (None, None)

    return {
        "config_name": name,
        "model_group": group,
        "hidden": hidden,
        "input": input_,
        "aug": config["aug"],
        "lr": config["lr"],
        "wd": config["wd"],
        "batch": config.get("batch_size"),
        "scheduler": config.get("scheduler"),
        "trainable_params": trainable_params,
        "n_seeds": len(seed_records),
        "seeds_present": [s for s, _, _, _ in seed_records],
        "val_macro_f1_mean": val_mean,
        "val_macro_f1_std": val_std,
        "val_macro_f1_per_seed": val_f1s,
        "test_macro_f1_mean": test_mean,
        "test_macro_f1_std": test_std,
        "test_macro_f1_per_seed": test_f1s if test_f1s else None,
    }


# ── per-group best/tie/selection ─────────────────────────────────────────────
def select_for_group(rows, metric):
    """best macro F1 on `metric` ("val" or "test"), the tied set (within
    TIE_TOLERANCE of it), and the selected config: fewest trainable params,
    then aug=='off', then higher wd. The tie-break rule itself never depends
    on `metric` — only which F1 column "best"/"tied" are computed from does."""
    f1_key = f"{metric}_macro_f1"
    best_f1 = max(r[f1_key] for r in rows)
    tied = [r for r in rows if best_f1 - r[f1_key] <= TIE_TOLERANCE]

    def tie_break_key(r):
        aug_rank = 0 if r["aug"] == "off" else 1          # prefer aug == "off"
        return (r["trainable_params"], aug_rank, -float(r["wd"]))  # prefer higher wd

    selected = min(tied, key=tie_break_key)
    return best_f1, tied, selected


def select_for_group_v2(rows, metric):
    """v2 counterpart of select_for_group(): best/tied computed on the
    MEAN macro F1 across seeds (f"{metric}_macro_f1_mean"); tie-break rule
    is select_for_group()'s (fewest params, then aug=='off', then higher
    wd) with two more levels appended: then batch size 256, then scheduler
    'none'."""
    f1_key = f"{metric}_macro_f1_mean"
    best_f1 = max(r[f1_key] for r in rows)
    tied = [r for r in rows if best_f1 - r[f1_key] <= TIE_TOLERANCE]

    def tie_break_key(r):
        aug_rank = 0 if r["aug"] == "off" else 1               # prefer aug == "off"
        batch_rank = 0 if int(r["batch"]) == 256 else 1        # prefer batch size 256
        scheduler_rank = 0 if r["scheduler"] == "none" else 1  # prefer no LR scheduler
        return (r["trainable_params"], aug_rank, -float(r["wd"]), batch_rank, scheduler_rank)

    selected = min(tied, key=tie_break_key)
    return best_f1, tied, selected


# ── LaTeX table writers ──────────────────────────────────────────────────────
def _row_cells(r, metric):
    """Shared per-row cell formatting used by both tables (everything except
    the Model column, which table_selected fills directly and table_tied
    fills via \\multirow — see callers)."""
    return (
        INPUT_DISPLAY[r["input"]],
        "Yes" if r["aug"] != "off" else "No",
        fmt_pow10(r["lr"]),
        fmt_pow10(r["wd"]),
        fmt_params(r["trainable_params"]),
        f"{r['val_macro_f1']:.3f}",
    )


def write_selected_table(path, selection, metric):
    """One row per group: Model | Input | Aug. | lr | wd | Params | Val F1 |
    Sel. F1 | Best F1 | Tied."""
    lines = [
        r"\begin{table}",
        r"  \centering",
        caption_for("selected", metric),
        r"  \begin{tabular}{llcccrrrrc}",
        r"    \toprule",
        r"    Model & Input & Aug. & lr & wd & Params & "
        r"Val F$_1$ & Sel. F$_1$ & Best F$_1$ & Tied \\",
        r"    \midrule",
    ]
    for group in GROUP_ORDER:
        entry = selection[group]
        r_ = entry["selected"]
        input_d, aug_d, lr_d, wd_d, params_d, val_f1_d = _row_cells(r_, metric)
        sel_f1 = r_[f"{metric}_macro_f1"]
        lines.append(
            f"    {GROUP_DISPLAY[group]} & {input_d} & {aug_d} & {lr_d} & {wd_d} & "
            f"{params_d} & {val_f1_d} & {sel_f1:.3f} & {entry['best_f1']:.3f} & "
            f"{len(entry['tied_rows'])} \\\\"
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_tied_table(path, selection, metric):
    """All tied configs per group, Model column \\multirow-spanned, selected
    row's F1 marked with $^\\dagger$: Model | Input | Aug. | lr | wd | Params |
    Val F1 | F1."""
    lines = [
        r"\begin{table}",
        r"  \centering",
        caption_for("tied", metric),
        r"  \begin{tabular}{llcccrrr}",
        r"    \toprule",
        r"    Model & Input & Aug. & lr & wd & Params & Val F$_1$ & F$_1$ \\",
        r"    \midrule",
    ]
    for gi, group in enumerate(GROUP_ORDER):
        entry = selection[group]
        tied_rows = entry["tied_rows"]
        selected_name = entry["selected"]["config_name"]
        n = len(tied_rows)
        # Sort worst-to-best isn't required; keep a stable, readable order
        # (best F1 first) without disturbing which row is \multirow-anchored.
        ordered = sorted(tied_rows, key=lambda r: r[f"{metric}_macro_f1"], reverse=True)
        for i, r_ in enumerate(ordered):
            model_cell = f"\\multirow{{{n}}}{{*}}{{{GROUP_DISPLAY[group]}}}" if i == 0 else ""
            input_d, aug_d, lr_d, wd_d, params_d, val_f1_d = _row_cells(r_, metric)
            f1_str = f"{r_[f'{metric}_macro_f1']:.3f}"
            if r_["config_name"] == selected_name:
                f1_str += r"$^\dagger$"
            lines.append(
                f"    {model_cell} & {input_d} & {aug_d} & {lr_d} & {wd_d} & "
                f"{params_d} & {val_f1_d} & {f1_str} \\\\"
            )
        if gi < len(GROUP_ORDER) - 1:
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_full_table(path, group, group_rows, metric, entry, has_batch, has_scheduler):
    """One row per grid configuration for `group`, sorted by `metric` macro F1
    descending. The selected row (entry["selected"]) is bolded; every row in
    entry["tied_rows"] (within TIE_TOLERANCE of the group's best, which
    includes the selected row itself) gets $^\\dagger$ appended to its test
    F1 cell. Input column is only emitted for head models (group !=
    "Supervised"); Batch/Scheduler columns are only emitted when has_batch/
    has_scheduler is True (i.e. those keys exist in grid_summary.csv's
    fieldnames — not the case today, kept for forward compatibility)."""
    include_input = group != "Supervised"
    f1_key = f"{metric}_macro_f1"
    tied_names = {r["config_name"] for r in entry["tied_rows"]}
    selected_name = entry["selected"]["config_name"]
    ordered = sorted(group_rows, key=lambda r: r[f1_key], reverse=True)

    cols = []
    if include_input:
        cols.append(("Input", "l"))
    cols.append(("Aug.", "c"))
    cols.append(("lr", "c"))
    cols.append(("wd", "c"))
    if has_batch:
        cols.append(("Batch", "c"))
    if has_scheduler:
        cols.append(("Scheduler", "c"))
    cols.append(("Params", "r"))
    cols.append((r"Val. F$_1$", "r"))
    cols.append((r"Test F$_1$", "r"))
    colspec = "".join(c for _, c in cols)
    header = " & ".join(h for h, _ in cols) + r" \\"
    ncols = len(cols)

    lines = [
        r"\begin{longtab}",  # aa.cls: longtable requires this wrapper (fails raw in two-column mode)
        rf"\begin{{longtable}}{{{colspec}}}",
        caption_for_full(group, metric) + r"\\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endfirsthead",
        rf"    \multicolumn{{{ncols}}}{{l}}{{\textit{{(continued)}}}} \\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endhead",
        r"    \midrule",
        rf"    \multicolumn{{{ncols}}}{{r}}{{\textit{{continued on next page}}}} \\",
        r"    \endfoot",
        r"    \bottomrule",
        r"    \endlastfoot",
    ]

    for r_ in ordered:
        cells = []
        if include_input:
            cells.append(INPUT_DISPLAY[r_["input"]])
        cells.append("Yes" if r_["aug"] != "off" else "No")
        cells.append(fmt_pow10(r_["lr"]))
        cells.append(fmt_pow10(r_["wd"]))
        if has_batch:
            cells.append(str(r_.get("batch", "")))
        if has_scheduler:
            cells.append(str(r_.get("scheduler", "")))
        cells.append(fmt_params(r_["trainable_params"]))
        cells.append(f"{r_['val_macro_f1']:.3f}")
        test_f1 = r_["test_macro_f1"]
        test_cell = f"{test_f1:.3f}" if test_f1 is not None else "--"
        if r_["config_name"] in tied_names:
            test_cell += r"$^\dagger$"
        cells.append(test_cell)
        if r_["config_name"] == selected_name:
            cells = [_bold_cell(c) for c in cells]
        lines.append("    " + " & ".join(cells) + r" \\")

    lines.append(r"\end{longtable}")
    lines.append(r"\end{longtab}")
    path.write_text("\n".join(lines) + "\n")


# ── v2 LaTeX table writers (mean $\pm$ std across seeds, batch/scheduler
#    columns always shown since both are real grid axes in v2) ─────────────
def fmt_mean_std(mean, std):
    return f"{mean:.3f} $\\pm$ {std:.3f}"


def _row_cells_v2(r, metric):
    """v2 counterpart of _row_cells(): lr/wd via fmt_sci (v2's lr grid isn't
    all exact powers of ten), plus the Batch/Scheduler columns, plus Val F1
    as mean $\\pm$ std instead of a single value."""
    return (
        INPUT_DISPLAY[r["input"]],
        "Yes" if r["aug"] != "off" else "No",
        fmt_sci(r["lr"]),
        fmt_sci(r["wd"]),
        str(r["batch"]),
        str(r["scheduler"]),
        fmt_params(r["trainable_params"]),
        fmt_mean_std(r["val_macro_f1_mean"], r["val_macro_f1_std"]),
    )


def write_selected_table_v2(path, selection, metric):
    """v2 counterpart of write_selected_table(): one row per group, with
    Batch/Scheduler columns and mean $\\pm$ std F1 columns. `selection`
    should only contain groups that actually have a selected row -- the
    caller is expected to have already filtered out any group with no
    complete configs yet (see run_v2()), so this iterates `selection`'s own
    keys (in GROUP_ORDER's relative order, since callers build it by
    filtering GROUP_ORDER) rather than the full GROUP_ORDER."""
    lines = [
        r"\begin{table*}",
        r"  \centering",
        caption_for_v2("selected", metric),
        r"  \begin{tabular}{llcccccrrrrc}",
        r"    \toprule",
        r"    Model & Input & Aug. & lr & wd & Batch & Scheduler & Params & "
        r"Val F$_1$ & Sel. F$_1$ & Best F$_1$ & Tied \\",
        r"    \midrule",
    ]
    for group in selection:
        entry = selection[group]
        r_ = entry["selected"]
        input_d, aug_d, lr_d, wd_d, batch_d, sched_d, params_d, val_f1_d = _row_cells_v2(r_, metric)
        sel_f1_d = fmt_mean_std(r_[f"{metric}_macro_f1_mean"], r_[f"{metric}_macro_f1_std"])
        best_f1_d = f"{entry['best_f1']:.3f}"
        lines.append(
            f"    {GROUP_DISPLAY[group]} & {input_d} & {aug_d} & {lr_d} & {wd_d} & "
            f"{batch_d} & {sched_d} & {params_d} & {val_f1_d} & {sel_f1_d} & "
            f"{best_f1_d} & {len(entry['tied_rows'])} \\\\"
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_tied_table_v2(path, selection, metric):
    """v2 counterpart of write_tied_table(): Batch/Scheduler columns and
    mean $\\pm$ std F1 columns. Iterates `selection`'s own keys, not
    GROUP_ORDER directly — see write_selected_table_v2()'s docstring."""
    lines = [
        r"\begin{table}",
        r"  \centering",
        caption_for_v2("tied", metric),
        r"  \begin{tabular}{llccccccrr}",
        r"    \toprule",
        r"    Model & Input & Aug. & lr & wd & Batch & Scheduler & Params & "
        r"Val F$_1$ & F$_1$ \\",
        r"    \midrule",
    ]
    group_list = list(selection)
    for gi, group in enumerate(group_list):
        entry = selection[group]
        tied_rows = entry["tied_rows"]
        selected_name = entry["selected"]["config_name"]
        n = len(tied_rows)
        f1_key_mean = f"{metric}_macro_f1_mean"
        ordered = sorted(tied_rows, key=lambda r: r[f1_key_mean], reverse=True)
        for i, r_ in enumerate(ordered):
            model_cell = f"\\multirow{{{n}}}{{*}}{{{GROUP_DISPLAY[group]}}}" if i == 0 else ""
            input_d, aug_d, lr_d, wd_d, batch_d, sched_d, params_d, val_f1_d = _row_cells_v2(r_, metric)
            f1_str = fmt_mean_std(r_[f1_key_mean], r_[f"{metric}_macro_f1_std"])
            if r_["config_name"] == selected_name:
                f1_str += r"$^\dagger$"
            lines.append(
                f"    {model_cell} & {input_d} & {aug_d} & {lr_d} & {wd_d} & "
                f"{batch_d} & {sched_d} & {params_d} & {val_f1_d} & {f1_str} \\\\"
            )
        if gi < len(group_list) - 1:
            lines.append(r"    \midrule")
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_full_table_v2(path, group, group_rows, metric, entry):
    """v2 counterpart of write_full_table(): one row per v2 config (not
    seed), sorted by MEAN `metric` macro F1 descending; Batch/Scheduler
    columns always shown (real grid axes in v2, unlike has_batch/
    has_scheduler's forward-compat-only gating in the v1 writer); F1
    columns are mean $\\pm$ std across seeds."""
    include_input = group != "Supervised"
    f1_key_mean = f"{metric}_macro_f1_mean"
    tied_names = {r["config_name"] for r in entry["tied_rows"]}
    selected_name = entry["selected"]["config_name"]
    ordered = sorted(group_rows, key=lambda r: r[f1_key_mean], reverse=True)

    cols = []
    if include_input:
        cols.append(("Input", "l"))
    cols += [("Aug.", "c"), ("lr", "c"), ("wd", "c"), ("Batch", "c"), ("Scheduler", "c")]
    cols += [("Params", "r"), (r"Val. F$_1$", "r"), (r"Test F$_1$", "r")]
    colspec = "@{\\extracolsep{\\fill}}" + "".join(c for _, c in cols)
    header = " & ".join(h for h, _ in cols) + r" \\"
    ncols = len(cols)

    lines = [
        r"% Requires \usepackage{longtable} and \usepackage{booktabs} in the preamble.",
        r"\begin{longtab}",  # aa.cls: longtable requires this wrapper (fails raw in two-column mode)
        r"\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt}",
        rf"\begin{{longtable}}{{{colspec}}}",
        caption_for_full_v2(group, metric) + r"\\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endfirsthead",
        rf"    \multicolumn{{{ncols}}}{{l}}{{\textit{{(continued)}}}} \\",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        r"    \endhead",
        r"    \midrule",
        rf"    \multicolumn{{{ncols}}}{{r}}{{\textit{{continued on next page}}}} \\",
        r"    \endfoot",
        r"    \bottomrule",
        r"    \endlastfoot",
    ]

    for r_ in ordered:
        cells = []
        if include_input:
            cells.append(INPUT_DISPLAY[r_["input"]])
        cells.append("Yes" if r_["aug"] != "off" else "No")
        cells.append(fmt_sci(r_["lr"]))
        cells.append(fmt_sci(r_["wd"]))
        cells.append(str(r_["batch"]))
        cells.append(str(r_["scheduler"]))
        cells.append(fmt_params(r_["trainable_params"]))
        cells.append(fmt_mean_std(r_["val_macro_f1_mean"], r_["val_macro_f1_std"]))
        if r_["test_macro_f1_mean"] is not None:
            test_cell = fmt_mean_std(r_["test_macro_f1_mean"], r_["test_macro_f1_std"])
        else:
            test_cell = "--"
        if r_["config_name"] in tied_names:
            test_cell += r"$^\dagger$"
        cells.append(test_cell)
        if r_["config_name"] == selected_name:
            cells = [_bold_cell(c) for c in cells]
        lines.append("    " + " & ".join(cells) + r" \\")

    lines.append(r"\end{longtable}")
    lines.append(r"\end{longtab}")
    path.write_text("\n".join(lines) + "\n")


# ── v2: table_marginal.tex -- per-hyperparameter sensitivity, from the same
#    `rows` grid_summary.csv is built from (not a re-read of that file) ─────
_MARGINAL_BLOCKS = [
    ("Input", "input", ["encoder", "projection"], lambda v: INPUT_DISPLAY[v]),
    ("Aug.", "aug", ["off", "quart_ext_nonoise"], lambda v: "Yes" if v != "off" else "No"),
    ("lr", "lr", [3e-4, 1e-3, 3e-3], fmt_sci),
    ("wd", "wd", [0, 1e-2, 1e-1], fmt_sci),
    ("Batch", "batch", [64, 256], str),
    ("Scheduler", "scheduler", ["none", "plateau"], str),
]


def write_marginal_table_v2(path, rows):
    """table_marginal.tex: one row per hyperparameter VALUE (grouped into a
    \\midrule-separated block per hyperparameter), one column per model
    group. Cell = "best / median" of test_macro_f1_mean over all configs of
    that model with that value (3 decimals); "--" if that model has no
    configs with this value (e.g. Supervised has no --input axis at all).
    Bolds only the "best" number (never the median), per hyperparameter
    block and per model column, for every value that ties the block's
    highest BEST test_macro_f1_mean at the displayed 3-decimal precision
    (not just the single exact-float maximum)."""
    lines = [
        r"\begin{table*}",
        r"  \centering",
        r"\caption{Sensitivity of the seed-1 grid to each hyperparameter. For each "
        r"value, the best and median mean test macro-F$_1$ (over training seeds "
        r"1-3) across all configurations of that model with this value. Full "
        r"per-configuration results are available online. Bold marks the best "
        r"value per hyperparameter and model.}"
        "\n" r"\label{tab:grid_seed1_v2_marginal}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        "    & " + " & ".join(GROUP_DISPLAY[g] for g in GROUP_ORDER) + r" \\",
        r"    \midrule",
    ]

    for block_i, (block_label, field, values, fmt_value) in enumerate(_MARGINAL_BLOCKS):
        if block_i > 0:
            lines.append(r"    \midrule")
        lines.append(rf"    \multicolumn{{{1 + len(GROUP_ORDER)}}}{{l}}{{\textbf{{{block_label}}}}} \\")

        # cell_data[(value, group)] = (best_f1, median_f1) or "--" (no matching configs)
        cell_data = {}
        for value in values:
            for group in GROUP_ORDER:
                if group == "Supervised" and field == "input":
                    cell_data[(value, group)] = "--"
                    continue
                f1s = [r["test_macro_f1_mean"] for r in rows
                       if r["model_group"] == group and r.get(field) == value
                       and r["test_macro_f1_mean"] is not None]
                if not f1s:
                    cell_data[(value, group)] = "--"
                    continue
                cell_data[(value, group)] = (max(f1s), statistics.median(f1s))

        # per model column, the block's highest BEST at 3-decimal (displayed)
        # precision -- every value that ties it there gets bolded, not just
        # the single highest exact-float value.
        best_rounded_for_group = {}
        for group in GROUP_ORDER:
            bests = [cell_data[(value, group)][0] for value in values
                     if isinstance(cell_data[(value, group)], tuple)]
            if bests:
                best_rounded_for_group[group] = round(max(bests), 3)

        for value in values:
            row_cells = [fmt_value(value)]
            for group in GROUP_ORDER:
                entry = cell_data[(value, group)]
                if entry == "--":
                    row_cells.append("--")
                else:
                    best_f1, median_f1 = entry
                    best_str = f"{best_f1:.3f}"
                    if round(best_f1, 3) == best_rounded_for_group.get(group):
                        best_str = _bold_cell(best_str)
                    row_cells.append(f"{best_str} / {median_f1:.3f}")
            lines.append("    " + " & ".join(row_cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n")


def _csv_row_out(r):
    """Flatten one row dict into the exact cell values grid_summary.csv (and
    grid_full.csv, which extends it with a "status" column) write out."""
    row_out = dict(r)
    row_out["val_f1_per_class"] = json.dumps(row_out["val_f1_per_class"])
    row_out["test_f1_per_class"] = (
        json.dumps(row_out["test_f1_per_class"]) if row_out["test_f1_per_class"] is not None else ""
    )
    return row_out


def _csv_row_out_v2(r):
    """v2 counterpart of _csv_row_out(): JSON-encodes the list-valued
    fields (seeds_present, val_macro_f1_per_seed, test_macro_f1_per_seed)."""
    row_out = dict(r)
    row_out["seeds_present"] = json.dumps(row_out["seeds_present"])
    row_out["val_macro_f1_per_seed"] = json.dumps(row_out["val_macro_f1_per_seed"])
    row_out["test_macro_f1_per_seed"] = (
        json.dumps(row_out["test_macro_f1_per_seed"])
        if row_out["test_macro_f1_per_seed"] is not None else ""
    )
    return row_out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid-dir", default="grids_seed1",
                    help="Which $PERSIST_DIR/outputs/<grid-dir>/ tree to summarise "
                         "(default: grids_seed1; e.g. grids_seed1_test for --eval-test runs).")
    ap.add_argument("--metric", choices=["val", "test"], default="val",
                    help="Which macro F1 the per-group best/tied/selection step "
                         "operates on (default: val). 'test' additionally requires "
                         "every config to have a test_metrics.json.")
    ap.add_argument("--seeds", default="1",
                    help="Comma-separated training seeds this grid was run at "
                         "(default: '1' -- the original single-seed layout, "
                         "unchanged). Pass e.g. '1,2,3' for the v2 "
                         "grids_seed1_v2 layout; see the module docstring.")
    return ap.parse_args()


def main():
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set.")
    grids_root = Path(persist_dir) / "outputs" / args.grid_dir

    if len(seeds) == 1:
        run_v1(args, grids_root)  # original single-seed behaviour, unchanged
    else:
        run_v2(args, grids_root, seeds)


def run_v1(args, grids_root):
    require_test = args.metric == "test"
    heads_dir = grids_root / "heads"
    supervised_dir = grids_root / "supervised"

    # ── 1. completeness check — stop before building anything if incomplete ──
    heads_raw, heads_missing, heads_incomplete = scan_grid(
        heads_dir, expected_heads_names(), require_test)
    sup_raw, sup_missing, sup_incomplete = scan_grid(
        supervised_dir, expected_supervised_names(), require_test)

    problems = []
    if len(heads_raw) != N_HEADS_EXPECTED:
        problems.append(f"heads: expected {N_HEADS_EXPECTED} complete configs, found {len(heads_raw)}")
    if len(sup_raw) != N_SUP_EXPECTED:
        problems.append(f"supervised: expected {N_SUP_EXPECTED} complete configs, found {len(sup_raw)}")
    missing_files = "config.json/val_metrics.json" + ("/test_metrics.json" if require_test else "")
    for label, missing, incomplete in [("heads", heads_missing, heads_incomplete),
                                        ("supervised", sup_missing, sup_incomplete)]:
        for name in missing:
            problems.append(f"  [{label}] MISSING (no directory): {name}")
        for name in incomplete:
            problems.append(f"  [{label}] INCOMPLETE (no {missing_files}): {name}")

    if problems:
        print("Grid is incomplete — fix the following before summarising:")
        for p in problems:
            print(p)
        sys.exit(1)

    print(f"Completeness check passed: {len(heads_raw)} heads + {len(sup_raw)} supervised configs "
          f"(grid-dir={args.grid_dir}, metric={args.metric}).")

    # ── 2. build the combined table ──────────────────────────────────────────
    rows = (
        [build_row(name, "heads", cfg, met, test_met) for name, cfg, met, test_met in heads_raw]
        + [build_row(name, "supervised", cfg, met, test_met) for name, cfg, met, test_met in sup_raw]
    )

    csv_path = grids_root / "grid_summary.csv"
    fieldnames = ["config_name", "model_group", "hidden", "input", "aug", "lr", "wd",
                  "trainable_params", "best_epoch", "val_macro_f1", "val_accuracy",
                  "val_f1_per_class", "test_macro_f1", "test_accuracy",
                  "test_f1_per_class", "n_test"]
    has_batch = "batch" in fieldnames
    has_scheduler = "scheduler" in fieldnames
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(_csv_row_out(r))
    print(f"Wrote {len(rows)} rows -> {csv_path}")

    # ── 3. per-group best/tied/selected (on --metric) ────────────────────────
    f1_key = f"{args.metric}_macro_f1"
    selection = {}
    print(f"\n{'=' * 70}\nPer-group selection (metric={args.metric}, "
          f"tie tolerance = {TIE_TOLERANCE})\n{'=' * 70}")
    for group in GROUP_ORDER:
        group_rows = [r for r in rows if r["model_group"] == group]
        best_f1, tied, selected = select_for_group(group_rows, args.metric)

        print(f"\n{group}  (best {f1_key} = {best_f1:.4f})")
        print(f"  Tied ({len(tied)} config(s) within {TIE_TOLERANCE}):")
        for r in sorted(tied, key=lambda r: r[f1_key], reverse=True):
            marker = " <= selected" if r is selected else ""
            val_note = f"  val_f1={r['val_macro_f1']:.4f}" if args.metric == "test" else ""
            print(f"    {r['config_name']:<45s} f1={r[f1_key]:.4f}{val_note}  "
                  f"params={r['trainable_params']:,}  aug={r['aug']:<18s} wd={r['wd']}{marker}")

        selection[group] = {
            "metric": args.metric,
            "best_f1": best_f1,
            "tied": [
                {"config_name": r["config_name"], f1_key: r[f1_key],
                 "val_macro_f1": r["val_macro_f1"],
                 "trainable_params": r["trainable_params"], "aug": r["aug"], "wd": r["wd"]}
                for r in tied
            ],
            # Full row dicts (not the slim summary above) — needed by the
            # LaTeX table writers below for columns like Input/lr that the
            # slim "tied" list doesn't carry. Not JSON-serialised as-is since
            # val_f1_per_class/test_f1_per_class are plain Python lists here;
            # selection.json below only writes the slim fields.
            "tied_rows": tied,
            "selected": selected,
        }

    selection_path = grids_root / "selection.json"
    with open(selection_path, "w") as f:
        # tied_rows is dropped here — selection.json keeps only the slim
        # "tied" list; the full rows exist solely for the LaTeX tables below.
        json.dump(
            {g: {k: v for k, v in entry.items() if k != "tied_rows"} for g, entry in selection.items()},
            f, indent=2,
        )
    print(f"\nWrote selection -> {selection_path}")

    # ── 4. LaTeX tables ───────────────────────────────────────────────────────
    selected_path = grids_root / "table_selected.tex"
    tied_path = grids_root / "table_tied.tex"
    write_selected_table(selected_path, selection, args.metric)
    write_tied_table(tied_path, selection, args.metric)
    print(f"Wrote {selected_path}")
    print(f"Wrote {tied_path}")

    # ── 5. grid_full.csv + table_full_<model>.tex (every config, per model) ──
    status_by_name = {}
    for group in GROUP_ORDER:
        entry = selection[group]
        for r in entry["tied_rows"]:
            status_by_name[r["config_name"]] = "tied"
        status_by_name[entry["selected"]["config_name"]] = "selected"

    full_csv_path = grids_root / "grid_full.csv"
    with open(full_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + ["status"])
        writer.writeheader()
        for r in rows:
            row_out = _csv_row_out(r)
            row_out["status"] = status_by_name.get(r["config_name"], "-")
            writer.writerow(row_out)
    print(f"Wrote {len(rows)} rows -> {full_csv_path}")

    for group in GROUP_ORDER:
        group_rows = [r for r in rows if r["model_group"] == group]
        full_path = grids_root / f"table_full_{GROUP_FILE_TAG[group]}.tex"
        write_full_table(full_path, group, group_rows, args.metric, selection[group],
                          has_batch, has_scheduler)
        print(f"Wrote {full_path}")


def run_v2(args, grids_root, seeds):
    """--seeds with >1 value (e.g. grids_seed1_v2, seeds=[1,2,3]): nested
    <config>/seed_<s>/ layout, mean/std-across-seeds aggregation, selection
    on the mean, batch/scheduler as real grid axes. See module docstring
    and scan_grid_v2()/build_row_v2()/select_for_group_v2() above for the
    v1-vs-v2 contract differences."""
    require_test = args.metric == "test"
    heads_dir = grids_root / "heads"
    supervised_dir = grids_root / "supervised"

    # ── 1. completeness check — hard-stop only on CORRUPTED runs; configs
    #    with fewer than len(seeds) present seeds (including zero) are just
    #    warned about, not fatal — see module docstring. ────────────────────
    heads_raw, heads_seed_warn, heads_hard_incomplete = scan_grid_v2(
        heads_dir, expected_heads_names_v2(), seeds, require_test)
    sup_raw, sup_seed_warn, sup_hard_incomplete = scan_grid_v2(
        supervised_dir, expected_supervised_names_v2(), seeds, require_test)
    # KNN/RF (scripts/train_knn_rf.py) live under the SAME heads_dir as the
    # torch-head configs, just with their own expected-names list.
    knn_raw, knn_seed_warn, knn_hard_incomplete = scan_grid_v2(
        heads_dir, expected_knn_names_v2(), seeds, require_test)
    rf_raw, rf_seed_warn, rf_hard_incomplete = scan_grid_v2(
        heads_dir, expected_rf_names_v2(), seeds, require_test)

    missing_files = "config.json/val_metrics.json" + ("/test_metrics.json" if require_test else "")
    hard_problems = []
    for label, hard_incomplete in [("heads", heads_hard_incomplete), ("supervised", sup_hard_incomplete),
                                    ("knn", knn_hard_incomplete), ("rf", rf_hard_incomplete)]:
        for name, s in hard_incomplete:
            hard_problems.append(f"  [{label}] CORRUPTED (no {missing_files}): {name}/seed_{s}")
    if hard_problems:
        print("Grid has corrupted run(s) — fix the following before summarising:")
        for p in hard_problems:
            print(p)
        sys.exit(1)

    n_heads_runs = sum(len(seed_records) for _, _, seed_records in heads_raw)
    n_sup_runs = sum(len(seed_records) for _, _, seed_records in sup_raw)
    n_knn_runs = sum(len(seed_records) for _, _, seed_records in knn_raw)
    n_rf_runs = sum(len(seed_records) for _, _, seed_records in rf_raw)
    n_expected_total = N_HEADS_EXPECTED_V2 + N_SUP_EXPECTED_V2 + N_KNN_EXPECTED_V2 + N_RF_EXPECTED_V2
    print(f"Completeness check: expected {N_HEADS_EXPECTED_V2} + {N_SUP_EXPECTED_V2} + "
          f"{N_KNN_EXPECTED_V2} + {N_RF_EXPECTED_V2} = {n_expected_total} configs x "
          f"{len(seeds)} seeds ({n_expected_total * len(seeds)} runs); "
          f"found {len(heads_raw)} + {len(sup_raw)} + {len(knn_raw)} + {len(rf_raw)} configs "
          f"with >=1 seed ({n_heads_runs} + {n_sup_runs} + {n_knn_runs} + {n_rf_runs} runs) "
          f"(grid-dir={args.grid_dir}, metric={args.metric}).")

    seed_warnings = heads_seed_warn + sup_seed_warn + knn_seed_warn + rf_seed_warn
    if seed_warnings:
        print(f"\nWARNING: {len(seed_warnings)} config(s) have fewer than {len(seeds)} seeds:")
        for name, n_present, n_expected in seed_warnings:
            note = "not yet started" if n_present == 0 else "partial"
            print(f"  {name}: {n_present}/{n_expected} seeds ({note})")

    # ── 2. build the combined table (one row per config, mean/std over its
    #    present seeds — configs with 0 present seeds have no row at all,
    #    already reported above) ────────────────────────────────────────────
    rows = (
        [build_row_v2(name, "heads", cfg, seed_records) for name, cfg, seed_records in heads_raw]
        + [build_row_v2(name, "supervised", cfg, seed_records) for name, cfg, seed_records in sup_raw]
        + [build_row_v2(name, "knn", cfg, seed_records) for name, cfg, seed_records in knn_raw]
        + [build_row_v2(name, "rf", cfg, seed_records) for name, cfg, seed_records in rf_raw]
    )

    csv_path = grids_root / "grid_summary.csv"
    fieldnames = ["config_name", "model_group", "hidden", "input", "aug", "lr", "wd",
                  "batch", "scheduler", "trainable_params", "n_seeds", "seeds_present",
                  "val_macro_f1_mean", "val_macro_f1_std", "val_macro_f1_per_seed",
                  "test_macro_f1_mean", "test_macro_f1_std", "test_macro_f1_per_seed"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(_csv_row_out_v2(r))
    print(f"\nWrote {len(rows)} rows -> {csv_path}")

    # ── 3. per-group best/tied/selected, on the MEAN of --metric ────────────
    f1_key_mean = f"{args.metric}_macro_f1_mean"
    selection = {}
    print(f"\n{'=' * 70}\nPer-group selection (metric={args.metric} mean across seeds, "
          f"tie tolerance = {TIE_TOLERANCE})\n{'=' * 70}")
    for group in GROUP_ORDER:
        group_rows = [r for r in rows if r["model_group"] == group]
        if not group_rows:
            print(f"\n{group}  — NO complete configs yet, skipping this group's tables.")
            selection[group] = None
            continue
        best_f1, tied, selected = select_for_group_v2(group_rows, args.metric)

        print(f"\n{group}  (best mean {f1_key_mean} = {best_f1:.4f})")
        print(f"  Tied ({len(tied)} config(s) within {TIE_TOLERANCE}):")
        for r in sorted(tied, key=lambda r: r[f1_key_mean], reverse=True):
            marker = " <= selected" if r is selected else ""
            val_note = (f"  val_f1_mean={r['val_macro_f1_mean']:.4f}"
                        if args.metric == "test" else "")
            print(f"    {r['config_name']:<55s} f1_mean={r[f1_key_mean]:.4f} "
                  f"(n_seeds={r['n_seeds']}){val_note}  params={r['trainable_params']:,}  "
                  f"aug={r['aug']:<18s} wd={r['wd']} batch={r['batch']} "
                  f"scheduler={r['scheduler']}{marker}")

        selection[group] = {
            "metric": args.metric,
            "best_f1": best_f1,
            "tied": [
                {"config_name": r["config_name"], f1_key_mean: r[f1_key_mean],
                 "val_macro_f1_mean": r["val_macro_f1_mean"], "n_seeds": r["n_seeds"],
                 "trainable_params": r["trainable_params"], "aug": r["aug"], "wd": r["wd"],
                 "batch": r["batch"], "scheduler": r["scheduler"]}
                for r in tied
            ],
            "tied_rows": tied,
            "selected": selected,
        }

    selection_path = grids_root / "selection.json"
    with open(selection_path, "w") as f:
        json.dump(
            {g: ({k: v for k, v in entry.items() if k != "tied_rows"} if entry else None)
             for g, entry in selection.items()},
            f, indent=2,
        )
    print(f"\nWrote selection -> {selection_path}")

    # ── 3b. per-(group, input) best/tied/selected -- same rule (select_for_group_v2),
    #    restricted to rows with that --input value. Supervised has no --input
    #    axis (input == "" always there, never "encoder"/"projection"), so it's
    #    skipped entirely; selection_by_input.json only ever has the head groups.
    #    This is purely additive -- `selection`/selection.json above are untouched. ──
    HEAD_INPUT_VALUES = ["encoder", "projection"]
    selection_by_input = {}
    print(f"\n{'=' * 70}\nPer-(group, input) selection (metric={args.metric} mean across "
          f"seeds, tie tolerance = {TIE_TOLERANCE})\n{'=' * 70}")
    for group in GROUP_ORDER:
        if group == "Supervised":
            continue
        group_rows = [r for r in rows if r["model_group"] == group]
        selection_by_input[group] = {}
        for input_value in HEAD_INPUT_VALUES:
            input_rows = [r for r in group_rows if r["input"] == input_value]
            if not input_rows:
                print(f"\n{group} / input={input_value}  — NO complete configs yet, skipping.")
                selection_by_input[group][input_value] = None
                continue
            best_f1, tied, selected = select_for_group_v2(input_rows, args.metric)
            print(f"\n{group} / input={input_value}  (best mean {f1_key_mean} = {best_f1:.4f})  "
                  f"selected={selected['config_name']}")
            selection_by_input[group][input_value] = {
                "metric": args.metric,
                "best_f1": best_f1,
                "tied": [
                    {"config_name": r["config_name"], f1_key_mean: r[f1_key_mean],
                     "val_macro_f1_mean": r["val_macro_f1_mean"], "n_seeds": r["n_seeds"],
                     "trainable_params": r["trainable_params"], "aug": r["aug"], "wd": r["wd"],
                     "batch": r["batch"], "scheduler": r["scheduler"]}
                    for r in tied
                ],
                "selected": selected,
            }

    selection_by_input_path = grids_root / "selection_by_input.json"
    with open(selection_by_input_path, "w") as f:
        json.dump(selection_by_input, f, indent=2)
    print(f"\nWrote per-input selection -> {selection_by_input_path}")

    # ── 3c. selection_main.json -- the project-wide decision that every main
    #    result uses the ENCODER (backbone) output for every head (SSL
    #    convention: classifiers read the backbone; the projection head
    #    serves only the BYOL training objective -- projection results are
    #    an appendix comparison, not a main result). Per head (every
    #    GROUP_ORDER entry except "Supervised"), this is simply
    #    selection_by_input[group]["encoder"] -- NOT a new selection pass.
    #    Supervised has no --input axis, so its entry is copied verbatim
    #    from `selection` (selection.json) above, UNCHANGED.
    #    selection.json itself is never modified -- this is purely additive,
    #    a separate file. Every downstream script that picks "the selected
    #    config" (scripts/summarise_production_seed2.py,
    #    jobs/sbatch_prod_heads_encoder_seed2_v2.sh,
    #    jobs/sbatch_prod_supervised_seed2_v2.sh) reads this file now,
    #    not selection.json. ─────────────────────────────────────────────────
    selection_main = {}
    for group in GROUP_ORDER:
        if group == "Supervised":
            selection_main[group] = selection[group]
            continue
        entry = selection_by_input.get(group, {}).get("encoder")
        if entry is None:
            print(f"\n{group}: no encoder selection yet (selection_by_input.json) -- "
                  "selection_main.json will have null for this group.")
        selection_main[group] = entry

    selection_main_path = grids_root / "selection_main.json"
    with open(selection_main_path, "w") as f:
        json.dump(
            {g: ({k: v for k, v in entry.items() if k != "tied_rows"} if entry else None)
             for g, entry in selection_main.items()},
            f, indent=2,
        )
    print(f"\nWrote main (encoder-for-heads) selection -> {selection_main_path}")

    # ── 4+5. LaTeX tables + grid_full.csv (skipping any group with no rows) ──
    active_groups = [g for g in GROUP_ORDER if selection[g] is not None]

    selected_path = grids_root / "table_selected.tex"
    tied_path = grids_root / "table_tied.tex"
    write_selected_table_v2(selected_path, {g: selection[g] for g in active_groups}, args.metric)
    write_tied_table_v2(tied_path, {g: selection[g] for g in active_groups}, args.metric)
    print(f"Wrote {selected_path}")
    print(f"Wrote {tied_path}")

    status_by_name = {}
    for group in active_groups:
        entry = selection[group]
        for r in entry["tied_rows"]:
            status_by_name[r["config_name"]] = "tied"
        status_by_name[entry["selected"]["config_name"]] = "selected"

    full_csv_path = grids_root / "grid_full.csv"
    with open(full_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + ["status"])
        writer.writeheader()
        for r in rows:
            row_out = _csv_row_out_v2(r)
            row_out["status"] = status_by_name.get(r["config_name"], "-")
            writer.writerow(row_out)
    print(f"Wrote {len(rows)} rows -> {full_csv_path}")

    for group in active_groups:
        group_rows = [r for r in rows if r["model_group"] == group]
        full_path = grids_root / f"table_full_{GROUP_FILE_TAG[group]}.tex"
        write_full_table_v2(full_path, group, group_rows, args.metric, selection[group])
        print(f"Wrote {full_path}")

    marginal_path = grids_root / "table_marginal.tex"
    write_marginal_table_v2(marginal_path, rows)
    print(f"Wrote {marginal_path}")


if __name__ == "__main__":
    main()
