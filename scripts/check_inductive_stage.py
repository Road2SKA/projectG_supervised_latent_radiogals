"""
check_inductive_stage.py — CPU-only, read-only verification for one stage
of the inductive-mode fold-0 chain (outputs/logs/inductive/00_audit.md,
01_pbn_provenance.md, 02_run_order.md). Never trains, fits, or re-scores
anything -- every check here reads an already-written log file, JSON
selection file, or .npy/.pt artifact and compares it against the expected
value from 02_run_order.md's own per-stage "Check" bullet.

Writes outputs/logs/inductive/checks_stage<N>.md and exits non-zero if any
individual check failed (prints a one-line PASS/FAIL summary either way).

Usage:
    python scripts/check_inductive_stage.py --stage 1
    python scripts/check_inductive_stage.py --stage 5 --fold 0

Only fold 0 is meaningfully supported right now (the inductive chain has
only ever been run for FOLDS=0 so far) -- --fold is exposed for when a
later fold's chain exists, not because this has been validated for it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hyperparameter_sweep"))

OUTPUTS = REPO_ROOT / "outputs"
INDUCTIVE_ROOT = OUTPUTS / "inductive"
LOG_ROOT = OUTPUTS / "logs" / "inductive"

GRID_BYOL = INDUCTIVE_ROOT / "grid_byol"
FINAL_BYOL = INDUCTIVE_ROOT / "final_byol"
GRID_CLF = INDUCTIVE_ROOT / "grid_classifiers"
FINAL_CLF = INDUCTIVE_ROOT / "final_classifiers"

GRID_POOL_SIZE = 4860     # len(train_idx) - |val_idx_f1 ∩ train_idx|, fold 0
FINAL_POOL_SIZE = 5468    # len(train_idx) - |earlystop_final_idx_f1|, fold 0
RANKME_MIN = 10.0

STAGE_DIR_NAME = {
    1: "01_grid", 2: "02_extract", 3: "03_score", 4: "04_select_v1",
    5: "05_grid_pbn", 6: "06_grid_classifiers", 7: "07_select_pbn",
    8: "08_final_backbones", 9: "09_final_pbn", 10: "10_prod", 11: "11_summarise",
}


class Check:
    def __init__(self, name, passed, detail=""):
        self.name = name
        self.passed = passed
        self.detail = detail


def _v1_config_names():
    """The 16 VICReg-ON config names, reusing score_nested_seed2.py's own
    canonical generator -- never re-derived by hand here."""
    import score_nested_seed2 as sns
    configs = sns.all_configs()
    return sorted(name for name, cfg in configs.items() if cfg["vic"])


def _latest_log_per_task(log_dir, job_name, n_tasks):
    """{task_idx: Path} for the most-recently-modified <job_name>-*_<task_idx>.out
    file under log_dir, for task_idx in range(n_tasks). Missing entries are
    simply absent from the returned dict (reported as a failure by the caller)."""
    if not log_dir.is_dir():
        return {}
    pattern = re.compile(rf"^{re.escape(job_name)}-\d+_(\d+)\.out$")
    best = {}
    for p in log_dir.iterdir():
        m = pattern.match(p.name)
        if not m:
            continue
        task_idx = int(m.group(1))
        if task_idx not in best or p.stat().st_mtime > best[task_idx].stat().st_mtime:
            best[task_idx] = p
    return {t: p for t, p in best.items() if t < n_tasks}


def _latest_log_single(log_dir, job_name):
    """Path to the most-recently-modified <job_name>-<jobid>.out under
    log_dir (non-array job), or None."""
    if not log_dir.is_dir():
        return None
    pattern = re.compile(rf"^{re.escape(job_name)}-\d+\.out$")
    candidates = [p for p in log_dir.iterdir() if pattern.match(p.name)]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _check_pool_size_and_rankme(log_text, expected_pool, label):
    checks = []
    pool_line = f"LI-BYOL pretraining pool: {expected_pool} images"
    checks.append(Check(f"{label}: pool size {expected_pool}", pool_line in log_text,
                         "" if pool_line in log_text else f"expected line {pool_line!r} not found"))
    checks.append(Check(f"{label}: no Traceback", "Traceback" not in log_text,
                         "" if "Traceback" not in log_text else "a Python traceback is present in the log"))
    m = re.search(
        r"\[COLLAPSE CHECK\] eval-mode standardized RankMe \(saved projections\)[^:]*:\s*"
        r"train=([\d.]+)\s+test=([\d.]+)", log_text)
    if m is None:
        checks.append(Check(f"{label}: eval-mode RankMe line present", False,
                             "no '[COLLAPSE CHECK] eval-mode standardized RankMe' line found"))
    else:
        train_rank, test_rank = float(m.group(1)), float(m.group(2))
        ok = train_rank >= RANKME_MIN and test_rank >= RANKME_MIN
        checks.append(Check(f"{label}: eval-mode RankMe >= {RANKME_MIN:.0f}", ok,
                             f"train={train_rank:.2f} test={test_rank:.2f}"))
    return checks


def _preciseBN_pool_size_check(ckpt_path, expected, label):
    import torch
    if not ckpt_path.is_file():
        return [Check(f"{label}: checkpoint exists", False, f"missing: {ckpt_path}")]
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    except Exception as e:  # noqa: BLE001 -- report, don't crash the whole stage check
        return [Check(f"{label}: checkpoint loads", False, f"{type(e).__name__}: {e}")]
    size = ckpt.get("preciseBN_pool_size")
    ok = size == expected
    return [Check(f"{label}: preciseBN_pool_size == {expected}", ok,
                  f"got {size!r}" if not ok else f"got {size}")]


def _selected_config_for_fold(fold):
    sel_path = GRID_BYOL / "selection" / f"selection_v1_fold{fold}.json"
    if not sel_path.is_file():
        return None
    with open(sel_path) as fh:
        return json.load(fh)["selected_config"]


# ── per-stage check functions ───────────────────────────────────────────────

def check_stage_1(fold):
    names = _v1_config_names()
    logs = _latest_log_per_task(LOG_ROOT / STAGE_DIR_NAME[1], "byol_hpsweep_nested_seed2", len(names))
    checks = [Check(f"stage 1: {len(names)} config logs found",
                     len(logs) == len(names),
                     f"found {len(logs)}/{len(names)} task logs under {LOG_ROOT / STAGE_DIR_NAME[1]}")]
    for i, name in enumerate(names):
        if i not in logs:
            checks.append(Check(f"config[{i}]={name}: log present", False, "no matching .out file"))
            continue
        text = logs[i].read_text(errors="replace")
        checks.extend(_check_pool_size_and_rankme(text, GRID_POOL_SIZE, f"config[{i}]={name}"))
    return checks


def check_stage_2(fold):
    names = _v1_config_names()
    checks = []
    for name in names:
        byol_dir = GRID_BYOL / "byol_runs" / name / "data_seed_2" / "training_seed_2" / f"cross_val_{fold}" / "data" / "byol"
        for fname in ("train_index.npy", "labelled_train_projections.npy", "labelled_train_encodings.npy"):
            p = byol_dir / fname
            checks.append(Check(f"{name}: {fname} exists", p.is_file(), "" if p.is_file() else str(p)))
    return checks


def check_stage_3(fold):
    sel_dir = GRID_BYOL / "selection"
    checks = []
    for fname in ("scores_full.csv", "lr_encoder_f1_table.csv", f"selection_fold{fold}.json"):
        p = sel_dir / fname
        checks.append(Check(f"stage 3: {fname} exists", p.is_file(), "" if p.is_file() else str(p)))
    sel_path = sel_dir / f"selection_fold{fold}.json"
    if sel_path.is_file():
        with open(sel_path) as fh:
            n = json.load(fh).get("n_configs_available")
        checks.append(Check("stage 3: n_configs_available == 16", n == 16, f"got {n!r}"))
    return checks


def check_stage_4(fold):
    sel_path = GRID_BYOL / "selection" / f"selection_v1_fold{fold}.json"
    checks = [Check(f"stage 4: selection_v1_fold{fold}.json exists", sel_path.is_file(),
                     "" if sel_path.is_file() else str(sel_path))]
    if sel_path.is_file():
        with open(sel_path) as fh:
            n = json.load(fh).get("n_configs_available")
        checks.append(Check("stage 4: n_configs_available == 16", n == 16, f"got {n!r}"))
    return checks


def check_stage_5(fold):
    selected = _selected_config_for_fold(fold)
    if selected is None:
        return [Check("stage 5: selected_config resolvable", False,
                       f"missing/unreadable selection_v1_fold{fold}.json")]
    ckpt = (GRID_BYOL / "byol_runs" / selected / "data_seed_2" / "training_seed_2"
            / f"cross_val_{fold}" / "byol_model_best_preciseBN.pt")
    return _preciseBN_pool_size_check(ckpt, GRID_POOL_SIZE, f"stage 5 ({selected})")


def check_stage_6(fold):
    import select_nested_seed2 as sns2
    checks = []
    for htag in sns2.HIDDEN_TAGS:
        for inp in sns2.INPUTS:
            group = f"{sns2.GROUP_TAG_FOR[htag]}_{inp}"
            for name in sns2.expected_names_heads(htag, inp):
                p = GRID_CLF / "heads" / name / f"fold_{fold}" / "val_metrics.json"
                checks.append(Check(f"heads/{group}/{name}: val_metrics.json exists", p.is_file(),
                                     "" if p.is_file() else str(p)))
    for inp in sns2.INPUTS:
        for name in sns2.expected_names_knn(inp):
            p = GRID_CLF / "knn_rf" / name / f"fold_{fold}" / "val_metrics.json"
            checks.append(Check(f"knn_rf/{name}: val_metrics.json exists", p.is_file(),
                                 "" if p.is_file() else str(p)))
        for name in sns2.expected_names_rf(inp):
            p = GRID_CLF / "knn_rf" / name / f"fold_{fold}" / "val_metrics.json"
            checks.append(Check(f"knn_rf/{name}: val_metrics.json exists", p.is_file(),
                                 "" if p.is_file() else str(p)))
    return checks


def check_stage_7(fold):
    groups = ["Linear_encoder", "Linear_projection", "MLP1_encoder", "MLP1_projection",
              "MLP2_encoder", "MLP2_projection", "KNN_encoder", "KNN_projection",
              "RF_encoder", "RF_projection"]
    sel_dir = GRID_CLF / "selection"
    return [Check(f"stage 7: selection_{g}_fold{fold}.json exists",
                  (sel_dir / f"selection_{g}_fold{fold}.json").is_file(),
                  "" if (sel_dir / f"selection_{g}_fold{fold}.json").is_file()
                  else str(sel_dir / f"selection_{g}_fold{fold}.json"))
            for g in groups]


def check_stage_8(fold):
    selected = _selected_config_for_fold(fold)
    if selected is None:
        return [Check("stage 8: selected_config resolvable", False,
                       f"missing/unreadable selection_v1_fold{fold}.json")]
    checks = []
    jobs = [
        ("train_final_backbones_nested_seed2_v1_labelfix", "labelfix sw0.1"),
        ("train_sw0_nested_seed2_v1", "sw0.0"),
    ]
    for job_name, label in jobs:
        p = _latest_log_single(LOG_ROOT / STAGE_DIR_NAME[8], job_name)
        if p is None:
            # array job with a single real task (index 0) under FOLDS=0
            logs = _latest_log_per_task(LOG_ROOT / STAGE_DIR_NAME[8], job_name, 1)
            p = logs.get(0)
        if p is None:
            checks.append(Check(f"stage 8 ({label}): log present", False,
                                 f"no matching .out file for {job_name} under {LOG_ROOT / STAGE_DIR_NAME[8]}"))
            continue
        text = p.read_text(errors="replace")
        checks.extend(_check_pool_size_and_rankme(text, FINAL_POOL_SIZE, f"stage 8 ({label})"))
    return checks


def check_stage_9(fold):
    selected = _selected_config_for_fold(fold)
    if selected is None:
        return [Check("stage 9: selected_config resolvable", False,
                       f"missing/unreadable selection_v1_fold{fold}.json")]
    checks = []
    for run_name, label in [
        (f"{selected}_sw0.1_f1_labelfix", "labelfix sw0.1"),
        (f"{selected}_sw0.0_f1", "sw0.0"),
    ]:
        ckpt = (FINAL_BYOL / "byol_runs" / run_name / "data_seed_2" / "training_seed_2"
                / f"cross_val_{fold}" / "byol_model_best_preciseBN.pt")
        checks.extend(_preciseBN_pool_size_check(ckpt, FINAL_POOL_SIZE, f"stage 9 ({label})"))
    return checks


def check_stage_10(fold):
    checks = []
    for sw, suffix in [("0.0", "sw0.0_f1"), ("0.1", "sw0.1_f1_labelfix")]:
        for group in ("Linear_encoder", "Linear_projection", "MLP1_encoder",
                       "MLP1_projection", "MLP2_encoder", "MLP2_projection"):
            p = FINAL_CLF / "wsup" / group / suffix / f"cross_val_{fold}" / "test_metrics.json"
            checks.append(Check(f"heads/{group}/sw{sw}: test_metrics.json exists", p.is_file(),
                                 "" if p.is_file() else str(p)))
        for group in ("KNN_encoder", "KNN_projection", "RF_encoder", "RF_projection"):
            p = FINAL_CLF / "wsup" / group / suffix / f"cross_val_{fold}" / "test_metrics.json"
            checks.append(Check(f"knn_rf/{group}/sw{sw}: test_metrics.json exists", p.is_file(),
                                 "" if p.is_file() else str(p)))
    return checks


def check_stage_11(fold):
    summary_dir = FINAL_CLF / "summary"
    return [Check(f"stage 11: {fname} exists", (summary_dir / fname).is_file(),
                  "" if (summary_dir / fname).is_file() else str(summary_dir / fname))
            for fname in ("long.csv", "means.csv", "paired.csv", "input_comparison.csv")]


STAGE_CHECKERS = {
    1: check_stage_1, 2: check_stage_2, 3: check_stage_3, 4: check_stage_4,
    5: check_stage_5, 6: check_stage_6, 7: check_stage_7, 8: check_stage_8,
    9: check_stage_9, 10: check_stage_10, 11: check_stage_11,
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True, choices=sorted(STAGE_CHECKERS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=LOG_ROOT)
    return ap.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    checks = STAGE_CHECKERS[args.stage](args.fold)
    n_pass = sum(1 for c in checks if c.passed)
    n_total = len(checks)
    all_passed = n_pass == n_total

    report_path = args.out_dir / f"checks_stage{args.stage}.md"
    lines = [
        f"# Inductive chain — stage {args.stage} checks (fold {args.fold})",
        "",
        f"**Result: {'PASS' if all_passed else 'FAIL'}** ({n_pass}/{n_total} checks passed)",
        "",
        "| check | status | detail |",
        "|---|---|---|",
    ]
    for c in checks:
        status = "PASS" if c.passed else "**FAIL**"
        detail = c.detail.replace("|", "\\|") if c.detail else ""
        lines.append(f"| {c.name} | {status} | {detail} |")
    lines.append("")
    report_path.write_text("\n".join(lines))

    print(f"Stage {args.stage}: {n_pass}/{n_total} checks passed -- {'PASS' if all_passed else 'FAIL'}")
    print(f"Wrote {report_path}")
    if not all_passed:
        print("FAILED checks:", file=sys.stderr)
        for c in checks:
            if not c.passed:
                print(f"  - {c.name}: {c.detail}", file=sys.stderr)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
