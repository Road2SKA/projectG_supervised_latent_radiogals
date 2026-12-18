"""Safety tests for jobs/seed_noise/submit_seed_noise_fold0.sh.

2026-12-18 incident: this chain's stage 4 (summarise) was passing the
bare chain SEEDS (default "3 4", the NEW replicate seeds only) straight
through as --export=ALL,SEEDS=..., which scripts/summarise_seed_noise.py
forwards verbatim to --seeds -- silently dropping the baseline
training_seed_2 replicate and reporting n=2 everywhere instead of n=3.
Separately, outputs/seed_noise/<pipeline>/data_splits must exist (as a
symlink to the single real outputs/data_splits tree) before stage 1 can
train anything --pool-exclude-name-gated in inductive mode; a missing
symlink there was the root cause of the inductive final-backbone jobs
silently training nothing (train_byol.py correctly exited 1, but the
--inductive job script had no post-hoc checkpoint check to catch it --
see sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh).

Like tests/test_submit_inductive_fold0_chain.py (the sibling chain script
this one is modelled on), the chain script itself hardcodes
SUPLAT_REPO_ROOT=/users/mbredber/p3_SUPLAT and always `cd`s there -- it is
not parameterised for a fake repo root. These tests run it for real
(DRY_RUN=1, so no `sbatch` call is ever reached -- doubly enforced by a
poison-pill stub binary on PATH, same technique as the sibling test file)
and use tmp_path ONLY for that stub binary and its call-recording files,
never for the target repo tree itself.
"""
import os
import re
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAIN_SCRIPT = REPO_ROOT / "jobs" / "seed_noise" / "submit_seed_noise_fold0.sh"
LIB_SCRIPT = REPO_ROOT / "jobs" / "seed_noise" / "lib_data_splits_symlink.sh"
PIPELINE_ROOTS = ["outputs/seed_noise/transductive", "outputs/seed_noise/inductive"]


def _make_stub_bin(tmp_path, body):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "sbatch"
    stub.write_text("#!/bin/bash\n" + body)
    mode = stub.stat().st_mode
    stub.chmod(mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def _run_chain(env_overrides, bin_dir, args=None, timeout=60):
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + ":" + env["PATH"]
    env.update({k: str(v) for k, v in env_overrides.items()})
    cmd = ["bash", str(CHAIN_SCRIPT)] + (args or [])
    return subprocess.run(
        cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=timeout,
    )


def _submitted_jobs(stdout):
    return set(re.findall(r"DRYRUN_(\w+)", stdout))


def test_dry_run_never_calls_sbatch_and_creates_both_data_splits_symlinks(tmp_path):
    """Poison-pill stub: a real sbatch call under DRY_RUN=1 writes a marker
    and fails the whole script (set -euo pipefail + JOBx=$(sbatch ...)
    capture) -- a passing (exit 0, no marker) run is the only way this
    test can pass. Also asserts both pipelines' data_splits symlink ends
    up correct -- this runs against the real repo tree (see module
    docstring), so it also pins down the already-fixed real state rather
    than re-creating a fake one."""
    marker = tmp_path / "SBATCH_WAS_CALLED"
    body = ('touch "' + str(marker) + '"\n'
            'echo "POISON: sbatch must never run under DRY_RUN=1" >&2\n'
            'exit 1\n')
    bin_dir = _make_stub_bin(tmp_path, body)

    result = _run_chain({"DRY_RUN": "1"}, bin_dir)

    assert not marker.exists(), (
        "sbatch was invoked during a DRY_RUN=1 run -- stdout:\n" + result.stdout
        + "\nstderr:\n" + result.stderr)
    assert result.returncode == 0, (
        "DRY_RUN=1 run did not exit 0\nstdout:\n" + result.stdout + "\nstderr:\n" + result.stderr)

    expected = {"JOB1_LABELFIX_transductive", "JOB1_SW0_transductive",
                "JOB1_LABELFIX_inductive", "JOB1_SW0_inductive",
                "JOB2_transductive", "JOB2_inductive",
                "JOB3_HEADS_transductive", "JOB3_KNNRF_transductive",
                "JOB3_HEADS_inductive", "JOB3_KNNRF_inductive", "JOB4"}
    assert _submitted_jobs(result.stdout) == expected

    for root in PIPELINE_ROOTS:
        link = REPO_ROOT / root / "data_splits"
        assert link.is_symlink(), f"{link} is not a symlink"
        assert os.readlink(link) == "../../data_splits"
        resolved = link.resolve()
        assert resolved == (REPO_ROOT / "outputs" / "data_splits").resolve()


def test_stage4_summarise_export_includes_baseline_seed_2(tmp_path):
    """Regression test for the exact 2026-12-18 bug: stage 4's --export
    SEEDS must be "2 <chain SEEDS>", never the bare chain SEEDS -- or
    summarise_seed_noise.py's --baseline-seed 2 falls outside --seeds and
    every n_trans/n_ind silently undercounts (now a hard error in that
    script too, but the chain should never trigger it in the first
    place)."""
    marker = tmp_path / "SBATCH_WAS_CALLED"
    bin_dir = _make_stub_bin(tmp_path, 'touch "' + str(marker) + '"\nexit 1\n')

    result = _run_chain({"DRY_RUN": "1", "SEEDS": "3 4"}, bin_dir)

    assert not marker.exists()
    assert result.returncode == 0, result.stderr
    summarise_line = [
        l for l in result.stderr.splitlines() if "sbatch_summarise_seed_noise.sh" in l][0]
    assert "--export=ALL,SEEDS=2 3 4 " in summarise_line, (
        "stage 4 must export SEEDS='2 3 4' (baseline + chain SEEDS), not the bare chain "
        "SEEDS -- line:\n" + summarise_line)
    # stage 1-3 jobs, by contrast, must keep the bare chain SEEDS (they only
    # train the NEW replicates, never re-train the baseline).
    stage1_line = [
        l for l in result.stderr.splitlines()
        if "sbatch_train_sw0_nested_seed2_v1.sh" in l and "transductive" in l][0]
    assert "SEEDS=3 4," in stage1_line


def _run_lib_call(root):
    """Sources the real lib_data_splits_symlink.sh (the exact code
    submit_seed_noise_fold0.sh itself sources -- not a copy) and calls
    ensure_data_splits_symlink against a tmp_path root."""
    return subprocess.run(
        ["bash", "-c", f'source "{LIB_SCRIPT}" && ensure_data_splits_symlink "$1"',
         "_", str(root)],
        capture_output=True, text=True, timeout=10,
    )


def test_ensure_data_splits_symlink_refuses_to_clobber_a_real_directory(tmp_path):
    """A non-symlink already occupying <root>/data_splits must hard-error,
    never be silently deleted/replaced -- this is the exact shape of the
    2026-12-16/18 incidents (an empty placeholder directory, and
    separately a real-but-redundant directory, both sitting where a
    symlink was expected). tmp_path only -- no real-repo mutation."""
    root = tmp_path / "seed_noise_root"
    (root / "data_splits" / "2").mkdir(parents=True)
    (root / "data_splits" / "2" / "marker.npy").write_text("not empty")

    result = _run_lib_call(root)

    assert result.returncode == 1
    assert "refusing to touch it" in result.stderr
    # must still be the original real directory, untouched.
    assert (root / "data_splits" / "2" / "marker.npy").is_file()
    assert not (root / "data_splits").is_symlink()


def test_ensure_data_splits_symlink_creates_it_when_absent(tmp_path):
    """tmp_path only -- no real-repo mutation. root is 2 levels under a
    fake outputs/, matching the real outputs/seed_noise/<pipeline> depth,
    so the hardcoded "../../data_splits" relative target resolves the
    same way it does for the real script."""
    real_splits = tmp_path / "outputs" / "data_splits"
    real_splits.mkdir(parents=True)
    root = tmp_path / "outputs" / "seed_noise" / "inductive"
    root.mkdir(parents=True)

    result = _run_lib_call(root)

    assert result.returncode == 0, result.stderr
    link = root / "data_splits"
    assert link.is_symlink()
    assert link.resolve() == real_splits.resolve()


def test_ensure_data_splits_symlink_is_idempotent_when_already_correct(tmp_path):
    real_splits = tmp_path / "outputs" / "data_splits"
    real_splits.mkdir(parents=True)
    root = tmp_path / "outputs" / "seed_noise" / "transductive"
    root.mkdir(parents=True)
    (root / "data_splits").symlink_to("../../data_splits")

    result = _run_lib_call(root)

    assert result.returncode == 0, result.stderr
    assert (root / "data_splits").resolve() == real_splits.resolve()
