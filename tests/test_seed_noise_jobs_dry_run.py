"""DRY_RUN tests for the seed-variance (seed-noise) replicate chain
(outputs/logs/seed_noise/, jobs/seed_noise/submit_seed_noise_fold0.sh):
the SEEDS/SEED_NOISE_ROOT additions to the 5 already-existing job scripts
this chain reuses (final-backbone labelfix/sw0, recalibrate, prod
heads/knn_rf). Nothing here ever runs python or touches the real repo's
outputs/ -- every fake selection/config/splits/backbone file a test needs
is built under tmp_path, with SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR
overridden via env (same pattern as tests/test_inductive_jobs_dry_run.py's
inductive_sandbox).

Two kinds of check:
  1. SEEDS/SEED_NOISE_ROOT both unset: DRY_RUN output is IDENTICAL to this
     same script's pre-seed-noise version (git HEAD, i.e. before this
     session's edits) -- for every (INDUCTIVE, FOLDS) combination the
     script already supported. This is the "byte-identical commands" check
     the task asked for.
  2. SEEDS/SEED_NOISE_ROOT set: seed dimension selects the right
     TRAINING_SEED per array task; OUTPUT_TREE/PROD_DIR/NESTED_FINAL_ROOT
     redirect under the new root; the classifier's own --seed equals
     TRAINING_SEED; OUT_DIR gets a training_seed_<N> subdirectory.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "jobs"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_head  # noqa: E402
import train_knn_rf  # noqa: E402
import train_supervised  # noqa: E402

LABELFIX_JOB = "byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh"
SW0_JOB = "byol_hyperparameter_tuning/sbatch_train_sw0_nested_seed2_v1.sh"
RECAL_JOB = "byol_hyperparameter_tuning/sbatch_recalibrate_final_backbones_nested_seed2.sh"
PROD_HEADS_JOB = "sbatch_prod_heads_nested_seed2_v1_pbn.sh"
PROD_KNNRF_JOB = "sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh"

# Real, case-statement-parseable LI-BYOL config name (matches ALL of
# pd128_*/*_qext_*/*_v1_*/*_wd1e-3_*/*lrstep in the final-backbone/
# recalibrate scripts' own SELECTED-parsing case statements).
SELECTED_CONFIG = "pd128_qext_v1_wd1e-3_lrstep"

_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\s*(?:CET|CEST|UTC)?")


def _strip_timestamps(text):
    return _TIMESTAMP_RE.sub("<TIMESTAMP>", text)


def _run_dry(script_path, env_overrides, timeout=90):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_overrides.items()})
    return subprocess.run(
        ["bash", str(script_path)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=timeout,
    )


def _head_text(relpath):
    result = subprocess.run(
        ["git", "show", f"HEAD:{relpath}"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"git show HEAD failed for {relpath}: {result.stderr}"
    return result.stdout


# The HEAD (pre-edit) version of sbatch_recalibrate_final_backbones_nested_
# seed2.sh hardcodes its repo/persist roots as PLAIN (un-overridable)
# assignments -- it had no SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR override at
# all until this session's edit, see that script's own comment -- rewritten
# on the temp copy below via _rewrite_hardcoded_root() so the HEAD
# comparison is run against the SAME sandbox tree the modified version
# sees, never the real repo.
#
# Deliberately NOT a blind string substitution of the bare path anywhere it
# appears in the file: every one of these 5 scripts ALSO hardcodes
# /users/mbredber/p3_SUPLAT/.venv as its VENV path (`source .../venv/bin/
# activate`), and prod_heads/prod_knn_rf additionally run under
# `set -euo pipefail` -- a first version of this rewrite replaced that
# occurrence too, pointing VENV at a sandbox dir with no .venv, so
# `source` failed and `set -e` killed the HEAD run before it printed
# anything (empty stdout, read as a real divergence). labelfix/sw0/
# recalibrate have no `set -e`, so the same corrupted `source` there was
# merely a non-fatal stderr warning -- which is why only the two
# set-e'd scripts broke. Only the two LITERAL hardcoded assignment lines
# recalibrate's HEAD text actually has (`REPO_ROOT=<path>` / `export
# PERSIST_DIR=<path>`, no `${VAR:-...}` wrapping -- that exact bare form
# never appears in VENV=/source-activate/#SBATCH-comment lines, or in any
# of the other 4 scripts' own `${SUPLAT_REPO_ROOT:-<path>}`-style
# fallbacks) are rewritten.
_RECAL_HARDCODED_REPO_ROOT_LINE = "REPO_ROOT=/users/mbredber/p3_SUPLAT"
_RECAL_HARDCODED_PERSIST_DIR_LINE = "export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT"


def _rewrite_hardcoded_root(text, sandbox_root):
    rewritten = text.replace(
        _RECAL_HARDCODED_PERSIST_DIR_LINE, f"export PERSIST_DIR={sandbox_root}"
    ).replace(
        _RECAL_HARDCODED_REPO_ROOT_LINE, f"REPO_ROOT={sandbox_root}")
    assert rewritten != text, (
        "rewrite_head_root was passed but neither hardcoded line was found -- "
        "this helper is only meant for scripts with recalibrate's exact "
        "un-overridable REPO_ROOT=/PERSIST_DIR= assignment form; passing it "
        "for a script that doesn't have that form is a silent no-op bug.")
    return rewritten


def _assert_dry_run_identical_to_head(script_relpath, env, task_ids, rewrite_head_root=None):
    """Runs the CURRENT (edited) job script and the pre-edit (git HEAD)
    version side by side, for every task_id, with the SAME env (never
    including SEEDS/SEED_NOISE_ROOT -- this is specifically the
    unset-override invariant). rewrite_head_root: sandbox root to
    substitute for the HEAD copy's own hardcoded repo/persist paths (see
    _rewrite_hardcoded_root) before running it -- so a script lacking (at
    HEAD) a working SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR override still
    reads the SAME (sandboxed, empty-unless-built) tree the modified
    version does, rather than falling through to the real repo."""
    assert "SEEDS" not in env and "SEED_NOISE_ROOT" not in env
    head_text = _head_text(f"jobs/{script_relpath}")
    if rewrite_head_root is not None:
        head_text = _rewrite_hardcoded_root(head_text, rewrite_head_root)
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
        fh.write(head_text)
        head_script = Path(fh.name)
    try:
        for task_id in task_ids:
            full_env = dict(env)
            full_env["SLURM_ARRAY_TASK_ID"] = task_id
            got = _run_dry(JOBS_DIR / script_relpath, full_env)
            want = _run_dry(head_script, full_env)
            assert _strip_timestamps(got.stdout) == _strip_timestamps(want.stdout), (
                f"{script_relpath} task {task_id} env={env}: output diverged from "
                f"pre-seed-noise (HEAD) version\n--- HEAD ---\n{want.stdout}\n"
                f"--- modified ---\n{got.stdout}")
    finally:
        head_script.unlink(missing_ok=True)


# ── sandbox builders -- everything lives under tmp_path, never the real repo ─

def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _build_byol_selection_sandbox(tmp_path):
    """Minimal sandbox for the final-backbone + recalibrate scripts: a
    parseable selection_v1_fold0.json (both outputs/ and outputs/inductive/)
    plus the one restrict-file labelfix's preflight checks for."""
    repo_root = tmp_path / "repo"
    for root in ("outputs", "outputs/inductive"):
        _write_json(repo_root / root / "grid_byol" / "selection" / "selection_v1_fold0.json",
                    {"selected_config": SELECTED_CONFIG})
        _touch(repo_root / root / "data_splits" / "2" / "cross_val_0" / "train_final_idx_f1.npy")
    return repo_root


HEAD_GROUPS = ["Linear_encoder", "Linear_projection", "MLP1_encoder",
               "MLP1_projection", "MLP2_encoder", "MLP2_projection"]
KNNRF_GROUPS = ["KNN_encoder", "KNN_projection", "RF_encoder", "RF_projection"]


# Both backbones the seed-noise chain ever actually trains (sw=0.0 plain,
# sw=0.1 via the labelfix path) -- matches sbatch_train_sw0_nested_seed2_v1.sh
# / sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh's own naming.
SEED_NOISE_BACKBONE_DIRS = ("cfgA_sw0.0_f1", "cfgA_sw0.1_f1_labelfix")


def _build_prod_sandbox(tmp_path, training_seed, groups_kind):
    """Builds a minimal but COMPLETE fixture under tmp_path so BOTH cells
    the seed-noise-restricted cell list enumerates (wsup, f=1, sw in
    {0.0, 0.1}) actually resolve and reach their real train_head.py/
    train_knn_rf.py [CMD] line for EVERY group -- backbone_config 'cfgA',
    backbone dirs SEED_NOISE_BACKBONE_DIRS, input=encoder/aug=off (no
    augmented-file requirement). Builds BOTH pipelines' trees plus both
    outputs/seed_noise/{transductive,inductive} trees so one sandbox covers
    every test in this module."""
    repo_root = tmp_path / "repo"
    for root in ("outputs", "outputs/inductive"):
        _write_json(repo_root / root / "grid_byol" / "selection" / "selection_v1_fold0.json",
                    {"selected_config": "cfgA"})

    groups = HEAD_GROUPS if groups_kind == "heads" else KNNRF_GROUPS
    tree_name = "heads" if groups_kind == "heads" else "knn_rf"
    for root in ("outputs", "outputs/inductive"):
        for group in groups:
            cfg_name = f"{group}_cfg"
            _write_json(repo_root / root / "grid_classifiers" / "selection" / f"selection_{group}_fold0.json",
                        {"selected_config": cfg_name})
            if groups_kind == "heads":
                cfg = {"input": "encoder", "hidden": "", "aug": "off", "lr": 0.001,
                       "wd": 0.1, "batch_size": 64, "scheduler": "none"}
            elif group.startswith("KNN"):
                cfg = {"input": "encoder", "classifier": "knn", "knn_k": 10, "knn_weights": "uniform"}
            else:
                cfg = {"input": "encoder", "classifier": "rf", "rf_n_estimators": 200,
                       "rf_max_depth": "none", "rf_min_samples_leaf": 1}
            _write_json(repo_root / root / "grid_classifiers" / tree_name / cfg_name / "fold_0" / "config.json", cfg)

    # SPLITS_DIR files (preflight) -- shared by both pipelines in this sandbox.
    for root in ("outputs/data_splits/2", "outputs/inductive/data_splits/2"):
        d = repo_root / root / "cross_val_0"
        for name in ("train_final_idx_f1.npy", "earlystop_final_idx_f1.npy", "test_idx.npy"):
            _touch(d / name)

    # Backbone dirs: <name>/data_seed_2/training_seed_<N>/cross_val_0/data/byol_preciseBN/
    for root in ("outputs/final_byol", "outputs/inductive/final_byol",
                 "outputs/seed_noise/transductive/final_byol", "outputs/seed_noise/inductive/final_byol"):
        for backbone_name in SEED_NOISE_BACKBONE_DIRS:
            byol_dir = (repo_root / root / "byol_runs" / backbone_name / "data_seed_2"
                        / f"training_seed_{training_seed}" / "cross_val_0" / "data" / "byol_preciseBN")
            for name in ("train_index.npy", "test_index.npy",
                         "labelled_train_encodings.npy", "test_encodings.npy"):
                _touch(byol_dir / name)

    return repo_root


def _sandbox_env(repo_root, **extra):
    env = {"SUPLAT_REPO_ROOT": str(repo_root), "SUPLAT_PERSIST_DIR": str(repo_root)}
    env.update(extra)
    return env


# ── 1. byte-identical-to-HEAD, SEEDS/SEED_NOISE_ROOT unset ──────────────────
#
# Each case is (script, extra_env, task_ids) -- INDUCTIVE=0 cases use that
# script's own default (5-fold or full-grid) array shape; INDUCTIVE=1 cases
# pin FOLDS=0 (this chain's only fold) and use small task ids spanning the
# "real work" / "no-op skip" boundary.

def _byol_sandbox_case(tmp_path, script, extra_env, task_ids):
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", **extra_env)
    # Only RECAL_JOB's HEAD text has the un-overridable hardcoded-root form
    # _rewrite_hardcoded_root looks for (see its own docstring) -- LABELFIX_JOB/
    # SW0_JOB already honor SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR at HEAD, so
    # no rewrite is needed (or safe to attempt: it would assert-fail as a
    # no-op, by design, rather than silently doing nothing).
    rewrite_root = repo_root if script == RECAL_JOB else None
    _assert_dry_run_identical_to_head(script, env, task_ids, rewrite_head_root=rewrite_root)


def _prod_sandbox_case(tmp_path, script, groups_kind, extra_env, task_ids):
    repo_root = _build_prod_sandbox(tmp_path, training_seed=2, groups_kind=groups_kind)
    env = _sandbox_env(repo_root, DRY_RUN="1", **extra_env)
    # prod_heads/prod_knn_rf already honor SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR
    # at HEAD -- no rewrite needed (see _byol_sandbox_case's comment; this is
    # also why a blind rewrite is actively dangerous here, see
    # _rewrite_hardcoded_root's docstring on the VENV/set-e incident).
    _assert_dry_run_identical_to_head(script, env, task_ids)


@pytest.mark.parametrize("script,extra_env,task_ids", [
    (LABELFIX_JOB, {"INDUCTIVE": "0"}, ["0", "1", "13", "64"]),
    (LABELFIX_JOB, {"INDUCTIVE": "1", "FOLDS": "0"}, ["0", "4"]),
    (SW0_JOB, {"INDUCTIVE": "0"}, ["0", "1", "4"]),
    (SW0_JOB, {"INDUCTIVE": "1", "FOLDS": "0"}, ["0", "4"]),
    (RECAL_JOB, {"INDUCTIVE": "0"}, ["0", "1", "9"]),
    (RECAL_JOB, {"INDUCTIVE": "1", "FOLDS": "0"}, ["0", "9"]),
])
def test_byol_jobs_unset_overrides_match_head(tmp_path, script, extra_env, task_ids):
    _byol_sandbox_case(tmp_path, script, extra_env, task_ids)


@pytest.mark.parametrize("script,groups_kind,extra_env,task_ids", [
    (PROD_HEADS_JOB, "heads", {"INDUCTIVE": "0"}, ["0", "4"]),
    (PROD_HEADS_JOB, "heads", {"INDUCTIVE": "1", "FOLDS": "0"}, ["0", "4"]),
    (PROD_KNNRF_JOB, "knn_rf", {"INDUCTIVE": "0"}, ["0", "4"]),
    (PROD_KNNRF_JOB, "knn_rf", {"INDUCTIVE": "1", "FOLDS": "0"}, ["0", "4"]),
])
def test_prod_jobs_unset_overrides_match_head(tmp_path, script, groups_kind, extra_env, task_ids):
    _prod_sandbox_case(tmp_path, script, groups_kind, extra_env, task_ids)


_RECAL_EXTRACT_FILES = (
    "train_index.npy", "labelled_train_projections.npy", "labelled_train_encodings.npy",
    "test_projections.npy", "test_encodings.npy", "test_index.npy",
)


def test_recalibrate_job_unset_overrides_match_head_when_checkpoint_exists(tmp_path):
    """Companion to the "fresh sandbox, nothing exists yet" cases above
    (which exercise the real [CMD] recalibrate_bn.py/extract_cv_projections.py
    lines): here the task 0 (backbone_idx=0, fold 0) checkpoint + all 6
    expected extraction files ALREADY exist in the sandbox, so BOTH the
    modified and the (root-rewritten) HEAD version must take their
    "[SKIP recalibrate]"/"[SKIP extract]" branch identically -- without the
    HEAD-side root rewrite this would previously pass the HEAD run reading
    the REAL repo's own already-recalibrated checkpoint instead (same
    [SKIP] text, different reason, and a real-repo read in a test that must
    never do that)."""
    repo_root = _build_byol_selection_sandbox(tmp_path)
    fold_dir = (repo_root / "outputs" / "final_byol" / "byol_runs"
                / f"{SELECTED_CONFIG}_sw0.1_f1_labelfix" / "data_seed_2" / "training_seed_2" / "cross_val_0")
    _touch(fold_dir / "byol_model_best_preciseBN.pt")
    for name in _RECAL_EXTRACT_FILES:
        _touch(fold_dir / "data" / "byol_preciseBN" / name)

    env = _sandbox_env(repo_root, DRY_RUN="1")
    _assert_dry_run_identical_to_head(RECAL_JOB, env, ["0"], rewrite_head_root=repo_root)

    out = _run_dry(JOBS_DIR / RECAL_JOB, {**env, "SLURM_ARRAY_TASK_ID": "0"}).stdout
    assert "[SKIP recalibrate]" in out
    assert "[SKIP extract]" in out


# ── 2. SEEDS dimension: final-backbone jobs ─────────────────────────────────

def test_labelfix_job_seeds_dimension_selects_training_seed(tmp_path):
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", INDUCTIVE="1", FOLDS="0", SEEDS="3 4")
    out0 = _run_dry(JOBS_DIR / LABELFIX_JOB, {**env, "SLURM_ARRAY_TASK_ID": "0"}).stdout
    out1 = _run_dry(JOBS_DIR / LABELFIX_JOB, {**env, "SLURM_ARRAY_TASK_ID": "1"}).stdout
    out2 = _run_dry(JOBS_DIR / LABELFIX_JOB, {**env, "SLURM_ARRAY_TASK_ID": "2"}).stdout
    assert "--training-seed 3" in out0
    assert "--training-seed 4" in out1
    assert "[SKIP]" in out2  # fold_pos = 2/2 = 1 >= N_FOLDS=1


def test_sw0_job_seeds_dimension_selects_training_seed(tmp_path):
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", INDUCTIVE="1", FOLDS="0", SEEDS="3 4")
    out0 = _run_dry(JOBS_DIR / SW0_JOB, {**env, "SLURM_ARRAY_TASK_ID": "0"}).stdout
    out1 = _run_dry(JOBS_DIR / SW0_JOB, {**env, "SLURM_ARRAY_TASK_ID": "1"}).stdout
    assert "--training-seed 3" in out0
    assert "--training-seed 4" in out1


def test_seed_noise_root_redirects_output_tree_and_restricts_grid(tmp_path):
    """SEED_NOISE_ROOT alone (INDUCTIVE unset/0) must ALSO restrict the
    labelfix grid to the single (sw=0.1, f=1) cell, same as INDUCTIVE=1."""
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", FOLDS="0", SEEDS="3",
                        SEED_NOISE_ROOT="outputs/seed_noise/transductive")
    out0 = _run_dry(JOBS_DIR / LABELFIX_JOB, {**env, "SLURM_ARRAY_TASK_ID": "0"}).stdout
    assert "--output-dir outputs/seed_noise/transductive/final_byol" in out0
    assert "--supervision-weight 0.1" in out0
    assert "training_seed=3" in out0


def test_sw0_job_seed_noise_root_suppresses_fractions_loop(tmp_path):
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", FOLDS="0", SEEDS="3",
                        SEED_NOISE_ROOT="outputs/seed_noise/transductive")
    out0 = _run_dry(JOBS_DIR / SW0_JOB, {**env, "SLURM_ARRAY_TASK_ID": "0"}).stdout
    assert "extract_cv_projections.py" not in out0


def test_recalibrate_job_seeds_dimension_3way_decomposition(tmp_path):
    # i -> backbone_idx = i % 2, rem = i / 2, seed_idx = rem % N_SEEDS, fold_pos = rem / N_SEEDS
    repo_root = _build_byol_selection_sandbox(tmp_path)
    env = _sandbox_env(repo_root, DRY_RUN="1", FOLDS="0", SEEDS="3 4",
                        SEED_NOISE_ROOT="outputs/seed_noise/inductive", INDUCTIVE="1")
    outs = {i: _run_dry(JOBS_DIR / RECAL_JOB, {**env, "SLURM_ARRAY_TASK_ID": str(i)}).stdout for i in range(4)}
    # task 0: backbone_idx=0 (sw0.1 labelfix), seed_idx=0 (seed 3)
    assert "training_seed=3" in outs[0] and "sw0.1_f1_labelfix" in outs[0]
    # task 1: backbone_idx=1 (sw0.0), seed_idx=0 (seed 3)
    assert "training_seed=3" in outs[1] and "sw0.0_f1" in outs[1]
    # task 2: backbone_idx=0, rem=1, seed_idx=1 (seed 4)
    assert "training_seed=4" in outs[2] and "sw0.1_f1_labelfix" in outs[2]
    # task 3: backbone_idx=1, rem=1, seed_idx=1 (seed 4)
    assert "training_seed=4" in outs[3] and "sw0.0_f1" in outs[3]
    for o in outs.values():
        assert "outputs/seed_noise/inductive/final_byol" in o


# ── 3. classifier-seed linkage + OUT_DIR/PROD_DIR redirection (full
#    successful-cell fixture, prod_heads and prod_knn_rf) ───────────────────

@pytest.mark.parametrize("job,groups_kind", [(PROD_HEADS_JOB, "heads"), (PROD_KNNRF_JOB, "knn_rf")])
def test_prod_job_unset_seed_noise_root_keeps_classifier_seed_1(tmp_path, job, groups_kind):
    repo_root = _build_prod_sandbox(tmp_path, training_seed=2, groups_kind=groups_kind)
    env = _sandbox_env(repo_root, DRY_RUN="1", FOLDS="0", SLURM_ARRAY_TASK_ID="0")
    out = _run_dry(JOBS_DIR / job, env).stdout
    cmd_lines = [l for l in out.splitlines() if l.startswith("[CMD]")]
    assert cmd_lines, f"no [CMD] line reached -- sandbox incomplete:\n{out}"
    assert "--seed 2" not in cmd_lines[0]  # default classifier seed is 1, not the backbone's training seed 2
    assert "--seed 1" in cmd_lines[0]


@pytest.mark.parametrize("job,groups_kind,groups", [
    (PROD_HEADS_JOB, "heads", HEAD_GROUPS),
    (PROD_KNNRF_JOB, "knn_rf", KNNRF_GROUPS),
])
def test_prod_job_seed_noise_root_links_classifier_seed_and_out_dir(tmp_path, job, groups_kind, groups):
    repo_root = _build_prod_sandbox(tmp_path, training_seed=3, groups_kind=groups_kind)
    env = _sandbox_env(repo_root, DRY_RUN="1", FOLDS="0", SLURM_ARRAY_TASK_ID="0", SEEDS="3",
                        SEED_NOISE_ROOT="outputs/seed_noise/transductive")
    out = _run_dry(JOBS_DIR / job, env).stdout
    assert "BACKBONE MISSING" not in out, out
    assert "MISSING INPUT FILE" not in out, out
    assert "training_seed_3" in out
    assert "seed_noise/transductive/final_classifiers" in out
    assert "seed_noise/transductive/final_byol" in out

    # Cell list restricted to exactly task=wsup, f=1, sw in {0.0, 0.1} --
    # 2 sw values x every group, no other (task, sw, f) cell enumerated at
    # all (not just skipped) -- see sbatch_prod_heads_nested_seed2_v1_pbn.sh/
    # sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh's SEED_NOISE_ROOT-gated
    # TASKS/SWS restriction.
    expected_n_cells = 2 * len(groups)
    cells_line = next(l for l in out.splitlines() if l.startswith("Cells:"))
    assert cells_line.endswith(f"= {expected_n_cells}"), cells_line
    cmd_lines = [l for l in out.splitlines() if l.startswith("[CMD]")]
    assert len(cmd_lines) == expected_n_cells, (
        f"expected exactly {expected_n_cells} [CMD] lines (2 sw x {len(groups)} groups), "
        f"got {len(cmd_lines)}:\n{out}")
    for cmd in cmd_lines:
        assert "sw0.05" not in cmd and "sw0.5" not in cmd and "sw1.0" not in cmd and "sw10.0" not in cmd
        assert "--seed 3" in cmd
        assert "cross_val_0/training_seed_3" in cmd


def test_seed_noise_is_an_allowed_output_subdir():
    """Without this, every train_head.py/train_knn_rf.py/train_supervised.py
    call this chain makes would sys.exit with '--out-dir must be inside one
    of [...]' the moment it actually ran -- the exact incident class
    tests/test_pbn_job_out_dirs_allowed.py guards the pre-existing subdirs
    against (job 5565868/5565869); outputs/seed_noise/ is a NEW top-level
    subdir that regex-based static check can't see (PROD_DIR="${SUPLAT_
    PERSIST_DIR}/${SEED_NOISE_ROOT}/final_classifiers" doesn't match its
    OUTPUT_ROOT_RE, which requires a literal .../outputs/<subdir> next),
    so it's asserted directly here instead."""
    assert "seed_noise" in train_head.ALLOWED_OUTPUT_SUBDIRS
    assert "seed_noise" in train_knn_rf.ALLOWED_OUTPUT_SUBDIRS
    assert "seed_noise" in train_supervised.ALLOWED_OUTPUT_SUBDIRS
