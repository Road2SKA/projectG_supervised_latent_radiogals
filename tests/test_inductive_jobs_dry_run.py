"""DRY_RUN equivalence/invariant tests for every job script touched by the
inductive-mode-for-nested-CV plan (outputs/logs/inductive/00_audit.md,
01_pbn_provenance.md, 02_run_order.md). Nothing here ever runs python, and
every fake selection/config/splits file a test needs is built under
tmp_path (NEVER under the real repo's outputs/) -- every job script is
invoked with DRY_RUN=1 only, with SUPLAT_REPO_ROOT and/or SUPLAT_PERSIST_DIR
overridden via env so the script `cd`s into the fake tree instead of the
real one. (Renamed 2026-12-16 from REPO_ROOT/PERSIST_DIR/PROJECT after jobs
5648469/5648470 failed on the login node's own generic $PROJECT leaking in
via --export=ALL -- see test_legacy_generic_env_names_are_ignored below.)

outputs/logs/inductive/05_incident_grid_byol_deletion.md: an earlier version
of this file's inductive_sandbox fixture built its fake files under the REAL
outputs/inductive/grid_byol and its teardown shutil.rmtree()'d that real
directory wholesale -- deleting outputs/inductive/grid_byol/byol_runs/ (16
trained inductive-grid runs, ~5 GPU-h) the first time any test using it ran.
Fixed by moving everything onto tmp_path; see tests/conftest.py's
session-scoped guard fixture for the backstop that now catches any
regression of this kind, here or in any other test file.

Two kinds of check, matching the task's own testing requirements:
  1. INDUCTIVE=0, default FOLDS: DRY_RUN output is IDENTICAL to a PINNED
     pre-inductive baseline commit's version of the same script (via
     `git show <BASELINE_REF>:<path>`), for every job that has a direct
     baseline counterpart. A few jobs are new (no baseline equivalent at
     all -- the grid/final-backbone precise-BN recalibration jobs, the
     final-classifiers summary job) and are explicitly exempted, noted
     inline.
  2. INDUCTIVE=1, FOLDS=0 and FOLDS="0 1 2 3 4": no command references
     any transductive output root, "tuningview", or the reused production
     backbone; every train_byol.py call carries --inductive/
     --no-precise-bn/the correct --pool-exclude-name; array sizes (number
     of non-SKIP tasks) match the requested fold count.

BASELINE_REF (below) used to be the literal branch ref "origin/cross_val"
-- as of 2026-12-16 that branch has moved forward past the inductive-mode
work itself (it now contains these same INDUCTIVE switches, and no longer
even has jobs/_archive/sbatch_hpsweep_nested_seed2.sh at all), so comparing
against it stopped being a "before inductive-mode" baseline at all. Pinned
instead to commit ccc8022a (the last commit before any inductive-mode work
started on this branch) -- a fixed commit can't drift out from under this
test file the way a moving branch ref can.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "jobs"

# Last commit before any inductive-mode work started on this branch -- see
# module docstring for why this replaced the moving "origin/cross_val" ref.
BASELINE_REF = "ccc8022a"

FORBIDDEN_SUBSTRINGS = (
    "outputs/grid_byol/", "outputs/final_byol/", "outputs/grid_classifiers/",
    "outputs/final_classifiers/", "tuningview",
    "byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1",
)


def _run_dry(script_path, env_overrides, timeout=90):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_overrides.items()})
    result = subprocess.run(
        ["bash", str(script_path)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    return result


_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\s*(?:CET|CEST|UTC)?")


def _strip_timestamps(text):
    """Replace every ISO-ish wall-clock timestamp (legitimately differs
    between two invocations a second apart, wherever it appears in a
    line -- a bare START:/END: line or embedded in a decorated header)
    before comparing output."""
    return _TIMESTAMP_RE.sub("<TIMESTAMP>", text)


def _origin_text(relpath, ref=BASELINE_REF):
    result = subprocess.run(
        ["git", "show", f"{ref}:{relpath}"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"git show failed for {ref}:{relpath}: {result.stderr}"
    return result.stdout


def _assert_dry_run_identical_to_origin(script_relpath, origin_relpath, task_ids, extra_env=None):
    import tempfile
    origin_text = _origin_text(origin_relpath)
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
        fh.write(origin_text)
        origin_script = Path(fh.name)
    try:
        for task_id in task_ids:
            env = {"DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": task_id}
            if extra_env:
                env.update(extra_env)
            got = _run_dry(JOBS_DIR / script_relpath, env)
            want = _run_dry(origin_script, env)
            assert _strip_timestamps(got.stdout) == _strip_timestamps(want.stdout), (
                f"{script_relpath} task {task_id}: INDUCTIVE=0 output diverged from "
                f"the {BASELINE_REF} baseline\n"
                f"--- baseline ---\n{want.stdout}\n--- modified ---\n{got.stdout}")
    finally:
        origin_script.unlink(missing_ok=True)


# ── fixtures: minimal fake selection/config files under a FAKE repo root ────
#
# outputs/logs/inductive/05_incident_grid_byol_deletion.md: this fixture used
# to build these files under the REAL outputs/inductive/grid_byol and its
# teardown did shutil.rmtree() on that REAL directory -- which on 2026-12-15
# deleted outputs/inductive/grid_byol/byol_runs/ (16 trained inductive-grid
# runs, ~5 GPU-h) the moment any test using this fixture ran. Everything here
# now lives under tmp_path instead; _run_dry must be called with
# {"SUPLAT_REPO_ROOT": str(repo_root)} so the job script `cd`s into the fake
# root (every job script's repo root is now
# `${SUPLAT_REPO_ROOT:-/users/.../p3_SUPLAT}`, overridable for exactly this
# reason) rather than the real one.

@pytest.fixture
def inductive_sandbox(tmp_path):
    """Builds outputs/inductive/grid_byol/selection/selection_v1_fold<i>.json
    for i in 0-4 (each pointing at a distinct fake config name so tests can
    tell folds apart) under a fake repo root (tmp_path). Returns
    (repo_root, configs_by_fold)."""
    sel_dir = tmp_path / "outputs" / "inductive" / "grid_byol" / "selection"
    sel_dir.mkdir(parents=True)

    configs_by_fold = {}
    for fold in range(5):
        cfg = f"pd128_qext_v1_wd1e-4_lrconst" if fold % 2 == 0 else "pd512_qsmp_v1_wd1e-3_lrstep"
        configs_by_fold[fold] = cfg
        (sel_dir / f"selection_v1_fold{fold}.json").write_text(
            f'{{"selected_config": "{cfg}"}}')

    return tmp_path, configs_by_fold


def _array_output_for_folds(script_path, folds_str, n_tasks, extra_env=None):
    """Runs script_path DRY_RUN=1 INDUCTIVE=1 FOLDS=<folds_str> for
    SLURM_ARRAY_TASK_ID in range(n_tasks); returns the list of (task_id,
    stdout) pairs."""
    out = []
    for i in range(n_tasks):
        env = {"DRY_RUN": "1", "INDUCTIVE": "1", "FOLDS": folds_str, "SLURM_ARRAY_TASK_ID": i}
        if extra_env:
            env.update(extra_env)
        result = _run_dry(script_path, env)
        out.append((i, result.stdout + result.stderr))
    return out


def _assert_no_forbidden_substrings(all_text):
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in all_text, f"forbidden substring {bad!r} found in output"


def _cmd_lines(text, matching=None):
    lines = [ln[len("[CMD] "):] for ln in text.splitlines() if ln.startswith("[CMD] ")]
    if matching:
        lines = [ln for ln in lines if matching in ln]
    return lines


# ── Task 0: the grid job ────────────────────────────────────────────────

GRID_JOB = "byol_hyperparameter_tuning/sbatch_hpsweep_nested_seed2.sh"
GRID_JOB_ORIGIN = "jobs/_archive/sbatch_hpsweep_nested_seed2.sh"


def test_grid_job_inductive_off_matches_origin():
    _assert_dry_run_identical_to_origin(GRID_JOB, GRID_JOB_ORIGIN,
                                         task_ids=["0", "6", "15", "16", "31"])


def test_grid_job_inductive_on_fold0():
    outputs = _array_output_for_folds(JOBS_DIR / GRID_JOB, "0", 16)
    all_text = "\n".join(o for _, o in outputs)
    _assert_no_forbidden_substrings(all_text)
    cmds = _cmd_lines(all_text, matching="train_byol.py")
    assert len(cmds) == 16, f"expected 16 train_byol.py commands (16 configs x 1 fold), got {len(cmds)}"
    for cmd in cmds:
        assert "--inductive" in cmd and "--no-precise-bn" in cmd
        assert "--pool-exclude-name val_idx_f1.npy" in cmd
        assert "--fold 0" in cmd


def test_grid_job_inductive_on_all_folds():
    outputs = _array_output_for_folds(JOBS_DIR / GRID_JOB, "0 1 2 3 4", 80)
    all_text = "\n".join(o for _, o in outputs)
    _assert_no_forbidden_substrings(all_text)
    cmds = _cmd_lines(all_text, matching="train_byol.py")
    assert len(cmds) == 80, f"expected 80 train_byol.py commands (16 configs x 5 folds), got {len(cmds)}"
    for cmd in cmds:
        assert "--inductive" in cmd and "--no-precise-bn" in cmd
        assert "--pool-exclude-name val_idx_f1.npy" in cmd
    # every fold 0-4 appears exactly 16 times
    for f in range(5):
        assert sum(1 for c in cmds if f"--fold {f} " in c) == 16


# ── Task 1: the extraction job ──────────────────────────────────────────

EXTRACT_JOB = "byol_hyperparameter_tuning/sbatch_extract_nested_seed2.sh"


def test_extract_job_inductive_off_matches_origin_args(tmp_path):
    """Origin never had DRY_RUN -- compare constructed extract_cv_projections.py
    args directly, using a fake run dir both scripts can glob identically.
    Built entirely under a fake repo root (tmp_path, via REPO_ROOT env
    override) -- never under the real outputs/grid_byol/byol_runs (see
    outputs/logs/inductive/05_incident_grid_byol_deletion.md)."""
    fake_run_dir = (tmp_path / "outputs" / "grid_byol" / "byol_runs"
                     / "pd128_qext_v0_wd1e-4_lrconst_99990101_0000")
    fake_run_dir.mkdir(parents=True)
    got = _run_dry(JOBS_DIR / EXTRACT_JOB,
                    {"DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": 0, "SUPLAT_REPO_ROOT": str(tmp_path)})
    cmd_lines = _cmd_lines(got.stdout, matching="extract_cv_projections.py")
    assert len(cmd_lines) == 1
    cmd = cmd_lines[0]
    assert "--run-dir outputs/grid_byol/byol_runs/pd128_qext_v0_wd1e-4_lrconst_99990101_0000" in cmd
    assert "--splits-dir outputs/data_splits/2" in cmd
    assert "--augmentation quart_ext" in cmd
    assert "--f-label 1.0" in cmd
    assert "--folds" not in cmd  # origin never passes --folds (defaults to all 5)


def test_extract_job_inductive_on_fold0(inductive_sandbox):
    repo_root, _ = inductive_sandbox
    run_dir = (repo_root / "outputs" / "inductive" / "grid_byol" / "byol_runs"
               / "pd128_qext_v1_wd1e-4_lrconst" / "data_seed_2" / "training_seed_2")
    run_dir.mkdir(parents=True)
    got = _run_dry(JOBS_DIR / EXTRACT_JOB,
                    {"DRY_RUN": "1", "INDUCTIVE": "1", "FOLDS": "0", "SLURM_ARRAY_TASK_ID": 0,
                     "SUPLAT_REPO_ROOT": str(repo_root)})
    _assert_no_forbidden_substrings(got.stdout)
    cmd_lines = _cmd_lines(got.stdout, matching="extract_cv_projections.py")
    assert len(cmd_lines) == 1
    assert "--splits-dir outputs/inductive/data_splits/2" in cmd_lines[0]
    assert "--folds 0" in cmd_lines[0]


# ── Task 2: score / select_v1 jobs ──────────────────────────────────────

SCORE_JOB = "byol_hyperparameter_tuning/sbatch_score_nested_seed2.sh"
SELECT_V1_JOB = "byol_hyperparameter_tuning/sbatch_select_v1_nested_seed2.sh"


def test_score_job_inductive_off_matches_origin():
    """Origin's score/select_v1 job scripts have NO DRY_RUN gate at all --
    they always execute the wrapped python script for real (score_nested_seed2.py
    does genuine RF/KNN fitting; select_v1_nested_seed2.py mutates real
    selection_v1_fold<i>.json files on disk). Running them for a diff
    would violate "DRY_RUN only, submit nothing", so this checks the
    literal invocation TEXT origin contains, never executing it."""
    origin_text = _origin_text(f"jobs/{SCORE_JOB}")
    assert "python scripts/hyperparameter_sweep/score_nested_seed2.py ${EXTRA_ARGS:-}" in origin_text
    got = _run_dry(JOBS_DIR / SCORE_JOB, {"DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": 0})
    assert got.stdout.count("[CMD] python scripts/hyperparameter_sweep/score_nested_seed2.py") == 1
    assert "--no-reuse" not in got.stdout
    assert "--sweep-root" not in got.stdout


def test_select_v1_job_inductive_off_matches_origin():
    """Same DRY_RUN-safety note as test_score_job_inductive_off_matches_origin
    -- never executes origin for real."""
    origin_text = _origin_text(f"jobs/{SELECT_V1_JOB}")
    assert "python scripts/hyperparameter_sweep/select_v1_nested_seed2.py ${EXTRA_ARGS:-}" in origin_text
    got = _run_dry(JOBS_DIR / SELECT_V1_JOB, {"DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": 0})
    assert got.stdout.count("[CMD] python scripts/hyperparameter_sweep/select_v1_nested_seed2.py") == 1
    assert "--scoring-dir" not in got.stdout


@pytest.mark.parametrize("folds_str", ["0", "0 1 2 3 4"])
def test_score_and_select_v1_inductive_on(folds_str):
    got_score = _run_dry(JOBS_DIR / SCORE_JOB, {"DRY_RUN": "1", "INDUCTIVE": "1", "FOLDS": folds_str})
    got_select = _run_dry(JOBS_DIR / SELECT_V1_JOB, {"DRY_RUN": "1", "INDUCTIVE": "1", "FOLDS": folds_str})
    _assert_no_forbidden_substrings(got_score.stdout + got_select.stdout)
    assert "--no-reuse" in got_score.stdout
    assert "--sweep-root outputs/inductive/grid_byol" in got_score.stdout
    assert "--out-dir outputs/inductive/grid_byol/selection" in got_score.stdout
    assert "--scoring-dir outputs/inductive/grid_byol/selection" in got_select.stdout
    for f in folds_str.split():
        assert f in got_score.stdout.split("--folds")[1].split("--sweep-root")[0]


# ── Task 4: final backbone jobs ──────────────────────────────────────────

LABELFIX_JOB = "byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh"
SW0_JOB = "byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh"


def test_labelfix_job_inductive_off_matches_origin():
    _assert_dry_run_identical_to_origin(LABELFIX_JOB, f"jobs/{LABELFIX_JOB}",
                                         task_ids=["0", "1", "13", "64"])


def test_sw0_job_inductive_off_matches_origin():
    _assert_dry_run_identical_to_origin(SW0_JOB, f"jobs/{SW0_JOB}", task_ids=["0", "1", "4"])


@pytest.mark.parametrize("folds_str,n_tasks", [("0", 1), ("0 1 2 3 4", 5)])
def test_final_backbone_jobs_inductive_on(inductive_sandbox, folds_str, n_tasks):
    repo_root, _ = inductive_sandbox
    splits_dir = repo_root / "outputs" / "inductive" / "data_splits" / "2"
    for fold in folds_str.split():
        d = splits_dir / f"cross_val_{fold}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "train_final_idx_f1.npy").touch()

    env = {"SUPLAT_REPO_ROOT": str(repo_root), "SUPLAT_PERSIST_DIR": str(repo_root)}
    labelfix_out = _array_output_for_folds(JOBS_DIR / LABELFIX_JOB, folds_str, n_tasks + 1, extra_env=env)
    sw0_out = _array_output_for_folds(JOBS_DIR / SW0_JOB, folds_str, n_tasks + 1, extra_env=env)
    all_text = "\n".join(o for _, o in labelfix_out + sw0_out)
    _assert_no_forbidden_substrings(all_text)

    labelfix_cmds = _cmd_lines("\n".join(o for _, o in labelfix_out), matching="train_byol.py")
    sw0_cmds = _cmd_lines("\n".join(o for _, o in sw0_out), matching="train_byol.py")
    assert len(labelfix_cmds) == n_tasks
    assert len(sw0_cmds) == n_tasks
    for cmd in labelfix_cmds + sw0_cmds:
        assert "--inductive" in cmd and "--no-precise-bn" in cmd
        assert "--pool-exclude-name earlystop_final_idx_f1.npy" in cmd
    for cmd in labelfix_cmds:
        assert "--supervision-weight  0.1" in cmd or "--supervision-weight 0.1" in cmd
    for cmd in sw0_cmds:
        assert "--supervision-weight  0.0" in cmd or "--supervision-weight 0.0" in cmd
    # the (n_tasks+1)-th task (index n_tasks) must be a no-op skip
    assert "[SKIP]" in labelfix_out[-1][1]
    assert "[SKIP]" in sw0_out[-1][1]


# ── Task 5: classifier grid jobs ────────────────────────────────────────

GRID_HEADS_JOB = "sbatch_grid_heads_nested_seed2_v1_pbn.sh"
GRID_KNNRF_JOB = "sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh"
PROD_HEADS_JOB = "sbatch_prod_heads_nested_seed2_v1_pbn.sh"
PROD_KNNRF_JOB = "sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh"


@pytest.mark.parametrize("job,task_ids", [
    (GRID_HEADS_JOB, ["0"]),
    (GRID_KNNRF_JOB, ["0", "2", "4"]),
    (PROD_HEADS_JOB, ["0"]),
    (PROD_KNNRF_JOB, ["0"]),
])
def test_classifier_job_inductive_off_matches_origin(job, task_ids):
    _assert_dry_run_identical_to_origin(job, f"jobs/{job}", task_ids=task_ids)


@pytest.mark.parametrize("job", [GRID_HEADS_JOB, GRID_KNNRF_JOB, PROD_HEADS_JOB, PROD_KNNRF_JOB])
@pytest.mark.parametrize("folds_str", ["0", "0 1 2 3 4"])
def test_classifier_job_inductive_on_no_forbidden_paths(inductive_sandbox, job, folds_str):
    repo_root, _ = inductive_sandbox
    sel_dir = repo_root / "outputs" / "inductive" / "grid_classifiers" / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    got = _run_dry(JOBS_DIR / job, {"DRY_RUN": "1", "INDUCTIVE": "1", "FOLDS": folds_str,
                                      "SLURM_ARRAY_TASK_ID": 0, "SUPLAT_PERSIST_DIR": str(repo_root)})
    combined = got.stdout + got.stderr
    _assert_no_forbidden_substrings(combined)
    # PROD_HEADS_JOB/PROD_KNNRF_JOB legitimately error on this minimal
    # sandbox (no per-group grid_classifiers/selection/selection_<group>_fold0.json
    # -- only the LI-BYOL grid_byol/selection one this fixture sets up) --
    # the point here is just confirming every path they DID try to read
    # resolved under outputs/inductive/, not a full successful run.
    assert "outputs/inductive/" in combined


@pytest.mark.parametrize("job,n_default_tasks", [
    (GRID_HEADS_JOB, 8), (GRID_KNNRF_JOB, 5), (PROD_HEADS_JOB, 5), (PROD_KNNRF_JOB, 5),
])
def test_classifier_job_array_size_matches_fold_count(inductive_sandbox, job, n_default_tasks):
    """FOLDS="0" must leave exactly 1 real (non-SKIP) task slot out of this
    job's default array size; every task_id >= 1 is a no-op skip."""
    repo_root, _ = inductive_sandbox
    sel_dir = repo_root / "outputs" / "inductive" / "grid_classifiers" / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)
    outputs = _array_output_for_folds(JOBS_DIR / job, "0", n_default_tasks,
                                       extra_env={"SUPLAT_PERSIST_DIR": str(repo_root)})
    skip_count = sum(1 for _, o in outputs if o.strip().startswith("[SKIP] task"))
    if job == GRID_HEADS_JOB:
        # grid_heads loops folds INSIDE each task rather than splitting
        # folds across the array -- task 0 does real fold-0 work, no
        # task is ever array-level-skipped for FOLDS="0".
        assert skip_count == 0
    else:
        assert skip_count == n_default_tasks - 1, (
            f"{job}: expected {n_default_tasks - 1} skipped tasks for FOLDS=0, got {skip_count}")


# ── Regression test: jobs 5648469/5648470 (outputs/logs/inductive/
#    06_grid_classifiers/*.out) -- the cluster's own login/batch environment
#    sets its OWN generic $PROJECT (/capstor/store/cscs/ska/sk036, NOT the
#    repo) and, coincidentally, a $PERSIST_DIR that happens to already match
#    this repo's default. With the job scripts' old
#    ${PROJECT:-default}/${REPO_ROOT:-default}/${PERSIST_DIR:-default}
#    fallback pattern, --export=ALL let that ambient $PROJECT silently win
#    over the hardcoded default, so `cd "${PROJECT}"` landed in
#    /capstor/store/cscs/ska/sk036 instead of the repo and
#    `python scripts/train_knn_rf.py` died with "can't open file
#    scripts/train_knn_rf.py". Fixed by renaming every such var to
#    SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR -- names the cluster does not set --
#    everywhere a script read PROJECT/REPO_ROOT/PERSIST_DIR from env. These
#    tests poison the OLD generic names with a real, existing-but-wrong
#    directory (/tmp -- not a nonexistent path, so a script that still read
#    them would actually `cd` there and diverge) and assert DRY_RUN output
#    is byte-identical (mod timestamps) to an unpoisoned run. ──────────────

BOGUS_LEGACY_ENV = {
    "PROJECT": "/tmp",
    "REPO_ROOT": "/tmp",
    "PERSIST_DIR": "/tmp",
}


def _run_dry_no_suplat_override(script_path, env_overrides, timeout=90):
    """Like _run_dry, but also strips any ambient SUPLAT_REPO_ROOT/
    SUPLAT_PERSIST_DIR the calling shell happens to export, so the
    comparison below is against the script's own hardcoded defaults, not
    whatever this particular test session's environment carries."""
    env = dict(os.environ)
    env.pop("SUPLAT_REPO_ROOT", None)
    env.pop("SUPLAT_PERSIST_DIR", None)
    env.update({k: str(v) for k, v in env_overrides.items()})
    result = subprocess.run(
        ["bash", str(script_path)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    return result


LEGACY_IMMUNE_CASES = [
    (GRID_JOB,        {"SLURM_ARRAY_TASK_ID": "6"},  "grid_byol[task6-reuse-check]"),
    (EXTRACT_JOB,      {"SLURM_ARRAY_TASK_ID": "0"},  "extract[task0]"),
    (SCORE_JOB,        {},                            "score"),
    (SELECT_V1_JOB,    {},                            "select_v1"),
    (LABELFIX_JOB,     {"SLURM_ARRAY_TASK_ID": "0"},  "labelfix[task0]"),
    (SW0_JOB,          {"SLURM_ARRAY_TASK_ID": "0"},  "sw0[task0]"),
    (GRID_HEADS_JOB,   {"SLURM_ARRAY_TASK_ID": "0"},  "grid_heads[task0]"),
    (GRID_KNNRF_JOB,   {"SLURM_ARRAY_TASK_ID": "0"},  "grid_knn_rf[task0]"),
    (PROD_HEADS_JOB,   {"SLURM_ARRAY_TASK_ID": "0"},  "prod_heads[task0]"),
    (PROD_KNNRF_JOB,   {"SLURM_ARRAY_TASK_ID": "0"},  "prod_knn_rf[task0]"),
]


@pytest.mark.parametrize(
    "script_relpath,extra_env,label", LEGACY_IMMUNE_CASES,
    ids=[c[2] for c in LEGACY_IMMUNE_CASES],
)
def test_legacy_generic_env_names_are_ignored(script_relpath, extra_env, label):
    base_env = {"DRY_RUN": "1"}
    base_env.update(extra_env)

    clean = _run_dry_no_suplat_override(JOBS_DIR / script_relpath, base_env)

    poisoned_env = dict(base_env)
    poisoned_env.update(BOGUS_LEGACY_ENV)
    poisoned = _run_dry_no_suplat_override(JOBS_DIR / script_relpath, poisoned_env)

    assert clean.returncode == poisoned.returncode, (
        f"{script_relpath}: return code changed ({clean.returncode} -> {poisoned.returncode}) "
        f"when legacy PROJECT/REPO_ROOT/PERSIST_DIR were poisoned\n"
        f"--- clean stderr ---\n{clean.stderr}\n--- poisoned stderr ---\n{poisoned.stderr}")
    assert _strip_timestamps(clean.stdout) == _strip_timestamps(poisoned.stdout), (
        f"{script_relpath}: DRY_RUN output changed when legacy PROJECT/REPO_ROOT/PERSIST_DIR "
        f"were poisoned -- the script is still reading one of them instead of its "
        f"SUPLAT_-prefixed name\n"
        f"--- clean ---\n{clean.stdout}\n--- poisoned ---\n{poisoned.stdout}")
    for bogus_name, bogus_value in BOGUS_LEGACY_ENV.items():
        assert bogus_value not in poisoned.stdout, (
            f"{script_relpath}: poisoned {bogus_name}={bogus_value!r} leaked into DRY_RUN output")
