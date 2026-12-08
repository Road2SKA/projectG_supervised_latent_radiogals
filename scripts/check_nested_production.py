"""
check_nested_production.py — read-only audit of
outputs/production_nested_seed2/ while the "labelfix" contamination-fix
chain (jobs/byol_hyperparameter_tuning/
sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh +
sbatch_extract_nested_v1_labelfix_aug.sh +
jobs/sbatch_prod_heads_nested_seed2_v1.sh / sbatch_prod_knn_rf_nested_seed2_v1.sh)
runs. Never trains anything, never submits anything -- just inspects
test_metrics.json/val_metrics.json/config.json files already on disk.

Reproduces the exact cell enumeration of the three production job scripts
(jobs/sbatch_prod_heads_nested_seed2_v1.sh, sbatch_prod_supervised_nested_seed2_v1.sh,
sbatch_prod_knn_rf_nested_seed2_v1.sh) -- including the sw>0 "_labelfix"
output-path suffix the heads/KNN-RF scripts use (2026-12-07 contamination
fix) -- so "missing" here means the exact same thing those scripts' own
SKIP/BACKBONE-MISSING logic means.

Four checks (--check all runs all four; see also --check flags):
  completion   -- count test_metrics.json-present runs per fold/group
                  (expect 198 head runs/fold = 990 total, 7 Supervised/fold
                  = 35 total, 12 KNN/RF runs/fold = 60 total), listing every
                  missing cell's path.
  val-accuracy -- for heads only: mean val_metrics.json val_accuracy by sw,
                  comparing the OLD (pre-labelfix, un-suffixed) output path
                  against the NEW (_labelfix-suffixed) one, meaned over
                  folds and cells (groups x tasks) for that sw. sw=0.0 has
                  no old/new distinction (never suffixed) and is reported
                  as a single reference row.
  contamination -- for every completed head/KNN-RF run (either path), reads
                  config.json's "run_dir" (the backbone used) and flags any
                  run whose backbone has sw>0 but does NOT end in
                  "_labelfix" -- a result built on a pre-fix, early-stop-
                  contaminated backbone. Supervised has no "run_dir" at all
                  (no backbone) and is not part of this check.
  byol-subdir  -- for every completed head/KNN-RF run (current path only --
                  no old/new distinction here, this is orthogonal to the
                  labelfix fix), reads config.json's "byol_subdir_name"
                  (added to train_head.py/train_knn_rf.py alongside the
                  --byol-subdir-name flag -- see scripts/recalibrate_bn.py
                  and jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh) and
                  flags any run whose value doesn't match --expected-byol-
                  subdir (default "byol"). Results from before that field
                  existed have no such key at all; treated as legacy "byol"
                  (the only value possible before the flag existed), not
                  flagged, unless --expected-byol-subdir is something else.
                  Pass --expected-byol-subdir byol_preciseBN when auditing
                  outputs/final_classifiers/ to catch any run
                  that silently fell back to the un-recalibrated embeddings.

Usage:
    python scripts/check_nested_production.py
    python scripts/check_nested_production.py --prod-dir /some/other/dir
    python scripts/check_nested_production.py --check completion
    python scripts/check_nested_production.py \\
        --prod-dir outputs/final_classifiers \\
        --check byol-subdir --expected-byol-subdir byol_preciseBN
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_PROD_DIR = Path("outputs/production_nested_seed2")

FOLDS = [0, 1, 2, 3, 4]
HEAD_GROUPS = ["Linear_encoder", "Linear_projection", "MLP1_encoder",
               "MLP1_projection", "MLP2_encoder", "MLP2_projection"]
KNN_RF_GROUPS = ["KNN_encoder", "KNN_projection", "RF_encoder", "RF_projection"]
SW_VALUES_FULL = ["0.0", "0.05", "0.1", "0.5", "1.0", "10.0"]
SW_VALUES_FRACTIONS = ["0.0", "0.05", "0.1"]
F_FRACTIONS = ["0.05", "0.1", "0.25", "0.5", "1"]
SUPERVISED_FRACTIONS = ["0.05", "0.1", "0.25", "0.5", "1"]

BACKBONE_NAME_RE = re.compile(r"_sw([0-9.]+)_f([0-9.]+)(_labelfix)?$")


def is_prelabelfix_contaminated(backbone_name):
    """True if `backbone_name` (the "<config>_sw<sw>_f<f>[_labelfix]"
    backbone directory name -- NOT a full path) has sw>0 but is NOT a
    _labelfix backbone, i.e. it reads from a pre-labelfix, early-stop-
    contaminated backbone (see
    jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh).
    None if `backbone_name` can't be parsed as a backbone name at all --
    callers decide how to report that case. Shared with
    scripts/summarise_production_seed2.py's nested-layout backbone check
    (the "reuse the check from check_nested_production.py" contract --
    this is the one place the sw>0-requires-_labelfix rule is encoded)."""
    m = BACKBONE_NAME_RE.search(backbone_name)
    if not m:
        return None
    b_sw, _b_f, b_labelfix = m.groups()
    return b_sw != "0.0" and not b_labelfix


def labelfix_suffix(sw):
    """Mirrors jobs/sbatch_prod_heads_nested_seed2_v1.sh's RUN_SUFFIX logic:
    every sw except 0.0 gets a trailing _labelfix (2026-12-07 contamination
    fix) -- sw=0.0 training is label-independent, untouched by that fix."""
    return "_labelfix" if sw != "0.0" else ""


def head_cells():
    """(task, group, sw, f, label_set) for all 33 (task,sw,f) x 6 groups =
    198 cells, exactly matching jobs/sbatch_prod_heads_nested_seed2_v1.sh's
    own TASKS/SWS/FS/LABEL_SETS/GROUP_TAGS construction."""
    tasks = []
    for sw in SW_VALUES_FULL:
        tasks.append(("wsup", sw, "1", "initial_pure"))
    for sw in SW_VALUES_FRACTIONS:
        for f in F_FRACTIONS:
            tasks.append(("fractions", sw, f, "initial_pure"))
    for sw in SW_VALUES_FULL:
        tasks.append(("fri_vs_frii", sw, "1", "fri_vs_frii"))
    for sw in SW_VALUES_FULL:
        tasks.append(("multilabel", sw, "1", "initial_multilabel"))

    cells = []
    for task, sw, f, label_set in tasks:
        for group in HEAD_GROUPS:
            cells.append((task, group, sw, f, label_set))
    return cells


def supervised_cells():
    """(task, f) for the 7 cells/fold, matching
    jobs/sbatch_prod_supervised_nested_seed2_v1.sh's own TASKS/FS."""
    cells = [("fractions", f) for f in SUPERVISED_FRACTIONS]
    cells.append(("fri_vs_frii", "1"))
    cells.append(("multilabel", "1"))
    return cells


def knn_rf_cells():
    """(group, sw) for the 12 cells/fold (f=1 only, task="wsup" only),
    matching jobs/sbatch_prod_knn_rf_nested_seed2_v1.sh's own SWS/GROUP_TAGS."""
    cells = []
    for sw in SW_VALUES_FRACTIONS:
        for group in KNN_RF_GROUPS:
            cells.append((group, sw))
    return cells


def head_run_dir(prod_dir, task, group, sw, f, fold):
    run_suffix = f"sw{sw}_f{f}{labelfix_suffix(sw)}"
    return prod_dir / task / group / run_suffix / f"cross_val_{fold}"


def supervised_run_dir(prod_dir, task, f, fold):
    return prod_dir / task / "Supervised" / f"f{f}" / f"cross_val_{fold}"


def knn_rf_run_dir(prod_dir, group, sw, fold):
    run_suffix = f"sw{sw}_f1{labelfix_suffix(sw)}"
    return prod_dir / "wsup" / group / run_suffix / f"cross_val_{fold}"


# =============================================================================
# completion check
# =============================================================================
def check_completion(prod_dir):
    """Returns dict with per-category (n_expected, n_completed, missing_paths)."""
    results = {}

    missing = []
    n_expected = 0
    for fold in FOLDS:
        for task, group, sw, f, _label_set in head_cells():
            n_expected += 1
            run_dir = head_run_dir(prod_dir, task, group, sw, f, fold)
            if not (run_dir / "test_metrics.json").is_file():
                missing.append(run_dir)
    results["heads"] = dict(n_expected=n_expected, n_completed=n_expected - len(missing),
                             missing=missing)

    missing = []
    n_expected = 0
    for fold in FOLDS:
        for task, f in supervised_cells():
            n_expected += 1
            run_dir = supervised_run_dir(prod_dir, task, f, fold)
            if not (run_dir / "test_metrics.json").is_file():
                missing.append(run_dir)
    results["supervised"] = dict(n_expected=n_expected, n_completed=n_expected - len(missing),
                                  missing=missing)

    missing = []
    n_expected = 0
    for fold in FOLDS:
        for group, sw in knn_rf_cells():
            n_expected += 1
            run_dir = knn_rf_run_dir(prod_dir, group, sw, fold)
            if not (run_dir / "test_metrics.json").is_file():
                missing.append(run_dir)
    results["knn_rf"] = dict(n_expected=n_expected, n_completed=n_expected - len(missing),
                              missing=missing)

    return results


def print_completion(results):
    print("=" * 70)
    print("COMPLETION (test_metrics.json present)")
    print("=" * 70)
    for category, expected_total in (("heads", 990), ("supervised", 35), ("knn_rf", 60)):
        r = results[category]
        flag = "" if r["n_completed"] == expected_total == r["n_expected"] else "  <-- UNEXPECTED TOTAL"
        print(f"{category:>12}: {r['n_completed']}/{r['n_expected']} complete "
              f"(expected {expected_total}){flag}")
    for category in ("heads", "supervised", "knn_rf"):
        r = results[category]
        if r["missing"]:
            print(f"\n  Missing {category} cells ({len(r['missing'])}):")
            for p in r["missing"]:
                print(f"    {p}")


# =============================================================================
# val-accuracy (early-stop/monitor) check -- heads only
# =============================================================================
def _read_val_accuracy(run_dir):
    p = run_dir / "val_metrics.json"
    if not p.is_file():
        return None
    try:
        with open(p) as fh:
            return json.load(fh).get("val_accuracy")
    except (json.JSONDecodeError, OSError):
        return None


def tabulate_val_accuracy(prod_dir):
    """Returns {sw: {"old": [vals...], "new": [vals...]}} over every
    (fold, task, group, f) cell at that sw -- "old" is the un-suffixed path,
    "new" is the _labelfix-suffixed path. For sw=0.0 both lists are
    populated from the SAME (never-suffixed) path -- callers should treat
    sw=0.0 as a single reference, not an old-vs-new comparison."""
    by_sw = {sw: {"old": [], "new": []} for sw in SW_VALUES_FULL}
    for fold in FOLDS:
        for task, group, sw, f, _label_set in head_cells():
            old_run_suffix = f"sw{sw}_f{f}"
            new_run_suffix = f"sw{sw}_f{f}{labelfix_suffix(sw)}"
            old_dir = prod_dir / task / group / old_run_suffix / f"cross_val_{fold}"
            new_dir = prod_dir / task / group / new_run_suffix / f"cross_val_{fold}"
            v_old = _read_val_accuracy(old_dir)
            if v_old is not None:
                by_sw[sw]["old"].append(v_old)
            if new_run_suffix != old_run_suffix:
                v_new = _read_val_accuracy(new_dir)
                if v_new is not None:
                    by_sw[sw]["new"].append(v_new)
    return by_sw


def print_val_accuracy_table(by_sw):
    print("\n" + "=" * 70)
    print("HEADS: mean early-stop (val_metrics.json val_accuracy) by sw")
    print("=" * 70)
    print(f"{'sw':>6}  {'old n':>6} {'old mean':>9}  {'new(_labelfix) n':>18} {'new mean':>9}")
    for sw in SW_VALUES_FULL:
        vals = by_sw[sw]
        if sw == "0.0":
            n = len(vals["old"])
            mean = sum(vals["old"]) / n if n else float("nan")
            print(f"{sw:>6}  {n:>6} {mean:>9.4f}  {'(no labelfix split for sw=0)':>18} {'':>9}")
            continue
        n_old = len(vals["old"])
        mean_old = sum(vals["old"]) / n_old if n_old else float("nan")
        n_new = len(vals["new"])
        mean_new = sum(vals["new"]) / n_new if n_new else float("nan")
        print(f"{sw:>6}  {n_old:>6} {mean_old:>9.4f}  {n_new:>18} {mean_new:>9.4f}")
    print("\nExpectation: sw>0 'old' ~ 0.96-1.00 (early-stop contamination); "
          "sw>0 'new' should fall to roughly the sw=0 level (~0.8) once the "
          "labelfix chain has run.")


# =============================================================================
# contamination check -- flag any completed run whose backbone has sw>0 but
# isn't a _labelfix backbone
# =============================================================================
def _read_run_dir(config_path):
    try:
        with open(config_path) as fh:
            return json.load(fh).get("run_dir")
    except (json.JSONDecodeError, OSError):
        return None


def check_contamination(prod_dir):
    """Returns a list of (result_dir, backbone_name, reason) for every
    completed head/KNN-RF run whose backbone has sw>0 and is NOT a
    _labelfix backbone. Supervised is skipped entirely (config.json has no
    "run_dir" -- no backbone at all).

    Scans BOTH the old (un-suffixed) and new (_labelfix-suffixed) output
    paths for every sw>0 cell -- same dual-path scan as
    tabulate_val_accuracy() -- not just the "current" path, since stale
    results from before this fix existed are exactly what this check
    needs to catch."""
    flagged = []
    all_result_dirs = []
    for fold in FOLDS:
        for task, group, sw, f, _label_set in head_cells():
            old_suffix = f"sw{sw}_f{f}"
            new_suffix = f"sw{sw}_f{f}{labelfix_suffix(sw)}"
            all_result_dirs.append(prod_dir / task / group / old_suffix / f"cross_val_{fold}")
            if new_suffix != old_suffix:
                all_result_dirs.append(prod_dir / task / group / new_suffix / f"cross_val_{fold}")
        for group, sw in knn_rf_cells():
            old_suffix = f"sw{sw}_f1"
            new_suffix = f"sw{sw}_f1{labelfix_suffix(sw)}"
            all_result_dirs.append(prod_dir / "wsup" / group / old_suffix / f"cross_val_{fold}")
            if new_suffix != old_suffix:
                all_result_dirs.append(prod_dir / "wsup" / group / new_suffix / f"cross_val_{fold}")

    for result_dir in all_result_dirs:
        config_path = result_dir / "config.json"
        test_metrics_path = result_dir / "test_metrics.json"
        if not test_metrics_path.is_file() or not config_path.is_file():
            continue
        run_dir = _read_run_dir(config_path)
        if not run_dir:
            continue
        backbone_name = Path(run_dir).parent.parent.parent.name
        contaminated = is_prelabelfix_contaminated(backbone_name)
        if contaminated is None:
            flagged.append((result_dir, backbone_name, "UNPARSEABLE backbone name"))
        elif contaminated:
            flagged.append((result_dir, backbone_name, "pre-labelfix sw>0 backbone"))
    return flagged


def print_contamination(flagged):
    print("\n" + "=" * 70)
    print("CONTAMINATION CHECK (reads config.json's own run_dir, not just the path)")
    print("=" * 70)
    if not flagged:
        print("OK: no completed head/KNN-RF result reads from a pre-labelfix sw>0 backbone.")
        return
    print(f"FOUND {len(flagged)} result(s) reading from a pre-labelfix sw>0 backbone:")
    for result_dir, backbone_name, reason in flagged:
        print(f"  {result_dir}  ->  backbone={backbone_name}  ({reason})")


# =============================================================================
# byol-subdir check -- flag any completed run whose config.json records a
# different embeddings subdir than expected (e.g. a pbn-tree run that
# silently read data/byol/ instead of data/byol_preciseBN/)
# =============================================================================
def check_byol_subdir(prod_dir, expected_subdir_name):
    """Returns a list of (result_dir, actual_subdir_name) for every
    completed head/KNN-RF run whose config.json's "byol_subdir_name" field
    doesn't equal `expected_subdir_name`. Only scans the CURRENT path for
    each cell (head_run_dir/knn_rf_run_dir, with labelfix_suffix applied) --
    unlike check_contamination(), there's no old/new distinction here, this
    check is orthogonal to the labelfix fix. A missing key (results from
    before --byol-subdir-name/this field existed) is treated as legacy
    "byol", not flagged, unless expected_subdir_name is itself something
    other than "byol"."""
    flagged = []
    for fold in FOLDS:
        for task, group, sw, f, _label_set in head_cells():
            run_dir = head_run_dir(prod_dir, task, group, sw, f, fold)
            _flag_byol_subdir_mismatch(run_dir, expected_subdir_name, flagged)
        for group, sw in knn_rf_cells():
            run_dir = knn_rf_run_dir(prod_dir, group, sw, fold)
            _flag_byol_subdir_mismatch(run_dir, expected_subdir_name, flagged)
    return flagged


def _flag_byol_subdir_mismatch(run_dir, expected_subdir_name, flagged):
    config_path = run_dir / "config.json"
    test_metrics_path = run_dir / "test_metrics.json"
    if not test_metrics_path.is_file() or not config_path.is_file():
        return
    try:
        with open(config_path) as fh:
            actual = json.load(fh).get("byol_subdir_name", "byol")
    except (json.JSONDecodeError, OSError):
        return
    if actual != expected_subdir_name:
        flagged.append((run_dir, actual))


def print_byol_subdir(flagged, expected_subdir_name):
    print("\n" + "=" * 70)
    print(f"BYOL-SUBDIR CHECK (expected config.json byol_subdir_name == {expected_subdir_name!r})")
    print("=" * 70)
    if not flagged:
        print(f"OK: every completed head/KNN-RF result used byol_subdir_name={expected_subdir_name!r}.")
        return
    print(f"FOUND {len(flagged)} result(s) with an unexpected byol_subdir_name:")
    for result_dir, actual in flagged:
        print(f"  {result_dir}  ->  byol_subdir_name={actual!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prod-dir", type=Path, default=DEFAULT_PROD_DIR)
    ap.add_argument("--check",
                     choices=["all", "completion", "val-accuracy", "contamination", "byol-subdir"],
                     default="all")
    ap.add_argument("--expected-byol-subdir", default="byol",
                     help="Expected config.json \"byol_subdir_name\" value for the "
                          "byol-subdir check (default: byol; pass byol_preciseBN when "
                          "auditing a _pbn production tree).")
    args = ap.parse_args()

    if not args.prod_dir.is_dir():
        # Tolerate an archived/removed --prod-dir (e.g. production_nested_seed2/
        # packed into outputs/_archive/ once superseded by the _pbn tree) rather
        # than hard-exiting: every check function below already does its own
        # per-path .is_file() existence check (never raises on a missing
        # parent directory), so completion/val-accuracy/contamination/
        # byol-subdir all still run cleanly, just reporting everything as
        # missing/not-found -- useful for confirming "yes, this really is
        # fully archived" rather than refusing to even try.
        print(f"NOTE: --prod-dir {args.prod_dir} does not exist (archived?) -- "
              "every check below will report 0 found / all missing for that reason.")

    exit_code = 0
    if args.check in ("all", "completion"):
        results = check_completion(args.prod_dir)
        print_completion(results)

    if args.check in ("all", "val-accuracy"):
        by_sw = tabulate_val_accuracy(args.prod_dir)
        print_val_accuracy_table(by_sw)

    if args.check in ("all", "contamination"):
        flagged = check_contamination(args.prod_dir)
        print_contamination(flagged)
        if flagged:
            exit_code = 1

    if args.check in ("all", "byol-subdir"):
        flagged = check_byol_subdir(args.prod_dir, args.expected_byol_subdir)
        print_byol_subdir(flagged, args.expected_byol_subdir)
        if flagged:
            exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
