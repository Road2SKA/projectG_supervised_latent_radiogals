"""
summarise_grid_seed1.py — summarise the seed-1 head/supervised grid searches
(jobs/sbatch_grid_heads_seed1.sh + jobs/sbatch_grid_supervised_seed1.sh:
scripts/train_head.py and scripts/train_supervised.py output directories).

CPU only: this script never touches a GPU. The one place it builds a model
(to count trainable parameters) constructs it on CPU and never calls .cuda()/
.to(device) — see count_*_params() below.

--grid-dir (default "grids_seed1") selects which $PERSIST_DIR/outputs/<grid-dir>/
tree to summarise — e.g. "grids_seed1_test" for the --eval-test runs.

--metric {val, test} (default "val") selects which macro F1 the per-group
best/tied/selection step (step 3) operates on. With "test", test_metrics.json
is also required for completeness, and the per-group table/report always
shows val F1 alongside whichever metric was selected on. With the default
"val", test-set files are not required at all and, if absent, this behaves
exactly as before.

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
"""

import argparse
import csv
import json
import math
import os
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

# Model-group labels, in the order the task lists them.
GROUP_ORDER = ["linear head", "MLP 256", "MLP 512x256", "Supervised"]

TIE_TOLERANCE = 0.01  # "within 0.01" of the group's best macro F1

# ── LaTeX table display mappings ────────────────────────────────────────────
GROUP_DISPLAY = {
    "linear head": "Linear head",
    "MLP 256": "MLP (256)",
    "MLP 512x256": "MLP (512, 256)",
    "Supervised": "Supervised",
}
INPUT_DISPLAY = {"encoder": "Encoder", "projection": "Projection", "": "Images"}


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
        caption_for("selected", metric),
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
        caption_for("tied", metric),
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid-dir", default="grids_seed1",
                    help="Which $PERSIST_DIR/outputs/<grid-dir>/ tree to summarise "
                         "(default: grids_seed1; e.g. grids_seed1_test for --eval-test runs).")
    ap.add_argument("--metric", choices=["val", "test"], default="val",
                    help="Which macro F1 the per-group best/tied/selection step "
                         "operates on (default: val). 'test' additionally requires "
                         "every config to have a test_metrics.json.")
    return ap.parse_args()


def main():
    args = parse_args()
    require_test = args.metric == "test"

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set.")
    grids_root = Path(persist_dir) / "outputs" / args.grid_dir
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
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            row_out = dict(r)
            row_out["val_f1_per_class"] = json.dumps(row_out["val_f1_per_class"])
            row_out["test_f1_per_class"] = (
                json.dumps(row_out["test_f1_per_class"]) if row_out["test_f1_per_class"] is not None else ""
            )
            writer.writerow(row_out)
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


if __name__ == "__main__":
    main()
