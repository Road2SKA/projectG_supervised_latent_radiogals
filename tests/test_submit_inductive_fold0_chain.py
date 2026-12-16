"""Safety tests for jobs/byol_hyperparameter_tuning/submit_inductive_fold0_chain.sh.

2026-12-16 incident: `DRY_RUN=1 bash submit_inductive_fold0_chain.sh
--from-stage 6 --skip-stages 8,9` was run directly (to demonstrate the
chain-restart wiring) -- the script had NO dry-run gate of its own at the
time, so it called `sbatch` unconditionally for every should_run stage;
jobs 5652290-5652296 were genuinely submitted to the scheduler. The ONLY
reason nothing was actually trained/scored is that `--export=ALL` happened
to forward that same DRY_RUN=1 into each submitted job's OWN per-job
DRY_RUN flag -- a coincidence of env propagation, not a safety mechanism
(confirmed read-only afterwards: no val_metrics.json/test_metrics.json/
selection file was created).

The chain script now has its own CHAIN_DRY_RUN gate (captured from $DRY_RUN
and immediately unset, so it can never leak into a submitted job's own
environment) that skips every `sbatch` call entirely. Every test below
additionally never lets the real `sbatch` binary be reached AT ALL, via a
PATH-prepended stub -- this is a second, independent safety net: these
tests stay safe even if the script's own gate were buggy.
"""
import os
import re
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAIN_SCRIPT = REPO_ROOT / "jobs" / "byol_hyperparameter_tuning" / "submit_inductive_fold0_chain.sh"


def _make_stub_bin(tmp_path, body):
    """Writes an executable fake `sbatch` at tmp_path/bin/sbatch with the
    given shell body and returns that bin directory (to prepend onto
    PATH, so it shadows the real scheduler binary for every subprocess
    this test spawns)."""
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
    """Exact set of JOB<n> labels that got a DRYRUN_<label> placeholder --
    NOT a substring check: "JOB1" is a substring of "JOB10_HEADS", so
    `"DRYRUN_JOB1" in stdout` would false-positive whenever stage 10 ran
    without stage 1. \\w+ is greedy, so DRYRUN_(\\w+) captures the whole
    label (JOB10_HEADS, not just JOB1)."""
    return set(re.findall(r"DRYRUN_(\w+)", stdout))


def test_dry_run_never_calls_sbatch(tmp_path):
    """Poison-pill stub: if the DRY_RUN=1 gate ever actually called
    `sbatch`, this stub writes a marker and exits 1 -- which, under the
    chain script's `set -euo pipefail` and `JOBx=$(sbatch ...)` capture,
    aborts the whole script non-zero. A passing (exit 0, no marker) run
    is the only way this test can pass."""
    marker = tmp_path / "SBATCH_WAS_CALLED"
    body = 'touch "' + str(marker) + '"\n' \
           'echo "POISON: sbatch must never run under DRY_RUN=1" >&2\n' \
           'exit 1\n'
    bin_dir = _make_stub_bin(tmp_path, body)

    result = _run_chain({"DRY_RUN": "1"}, bin_dir)

    assert not marker.exists(), (
        "sbatch was invoked during a DRY_RUN=1 run -- stdout:\n" + result.stdout
        + "\nstderr:\n" + result.stderr)
    assert result.returncode == 0, (
        "DRY_RUN=1 run did not exit 0 (expected: prints only, no sbatch call)\n"
        "stdout:\n" + result.stdout + "\nstderr:\n" + result.stderr)
    assert "[DRY_RUN] sbatch --parsable" in result.stderr
    # every one of the 14 sbatch calls across all 11 default stages
    # (--from-stage defaults to 1) must have printed its own placeholder id
    expected = {"JOB1", "JOB2", "JOB3", "JOB4", "JOB5", "JOB6_HEADS",
                "JOB6_KNNRF", "JOB7", "JOB8_LABELFIX", "JOB8_SW0", "JOB9",
                "JOB10_HEADS", "JOB10_KNNRF", "JOB11"}
    assert _submitted_jobs(result.stdout) == expected


def test_dry_run_with_skip_stages_prints_only_the_resumed_stages(tmp_path):
    """The exact restart scenario from the incident: stages 1-5, 8, 9
    already complete, resume at 6 with 8/9 explicitly skipped. Stage 10
    must end up depending on stage 7 only."""
    marker = tmp_path / "SBATCH_WAS_CALLED"
    bin_dir = _make_stub_bin(tmp_path, 'touch "' + str(marker) + '"\nexit 1\n')

    result = _run_chain(
        {"DRY_RUN": "1"}, bin_dir,
        args=["--from-stage", "6", "--skip-stages", "8,9"],
    )

    assert not marker.exists()
    assert result.returncode == 0, result.stderr
    expected = {"JOB6_HEADS", "JOB6_KNNRF", "JOB7", "JOB10_HEADS", "JOB10_KNNRF", "JOB11"}
    assert _submitted_jobs(result.stdout) == expected
    # stage 10's dependency must resolve to stage 7 ONLY (8/9 skipped this
    # invocation, never resubmitted, so JOB9 is empty and build_dep falls
    # through to just JOB7 -- see the script's own header comment on
    # resuming a branch-join stage).
    assert re.search(r"--dependency=afterok:DRYRUN_JOB7\b", result.stderr), (
        "stage 10 should depend on stage 7 only\nstderr:\n" + result.stderr)


def test_real_submit_path_uses_stub_and_never_leaks_dry_run_env(tmp_path):
    """CHAIN_DRY_RUN=0 (the real-submission path) -- but `sbatch` on PATH
    is a logging stub, never the real scheduler, so this test is safe
    regardless of whether the script's own gate is correct. Also the
    direct regression check for 'never pass DRY_RUN into the jobs': an
    explicit DRY_RUN=0 in this test's env must not survive into the
    submitted job's own environment (the chain unsets it before building
    any --export=ALL argv)."""
    calls_dir = tmp_path / "calls"
    calls_dir.mkdir()
    calls_dir_s = str(calls_dir)
    body = (
        'n=$(ls "' + calls_dir_s + '" | wc -l)\n'
        'env > "' + calls_dir_s + '/call_${n}.env"\n'
        'echo "$@" > "' + calls_dir_s + '/call_${n}.argv"\n'
        'echo "999000${n}"\n'
    )
    bin_dir = _make_stub_bin(tmp_path, body)

    # DRY_RUN explicitly "0" (not unset) -- the chain must still strip it
    # from sbatch's environment, not merely rely on it already being unset.
    result = _run_chain({"DRY_RUN": "0"}, bin_dir, args=["--from-stage", "11"])

    assert result.returncode == 0, "stdout:\n" + result.stdout + "\nstderr:\n" + result.stderr
    call_envs = sorted(calls_dir.glob("call_*.env"))
    call_argvs = sorted(calls_dir.glob("call_*.argv"))
    assert len(call_envs) == 1, "expected exactly one sbatch call for --from-stage 11"
    # the stub is a plain subprocess, not real SLURM -- it inherits the
    # calling shell's actual environment (where SUPLAT_REPO_ROOT really is
    # `export`ed, and where DRY_RUN must be truly absent after `unset`).
    # INDUCTIVE=1/FOLDS=... are never real shell env vars in the chain
    # script at all -- they only ever exist as literal text inside the
    # `--export=ALL,INDUCTIVE=1,FOLDS=...` ARGUMENT real sbatch parses
    # itself, so that check belongs against argv, not env.
    env_text = call_envs[0].read_text()
    argv_text = call_argvs[0].read_text()
    assert "DRY_RUN=" not in env_text, (
        "DRY_RUN leaked into a submitted job's environment:\n" + env_text)
    assert "SUPLAT_REPO_ROOT=" in env_text
    assert "--export=ALL,INDUCTIVE=1,FOLDS=" in argv_text, argv_text
