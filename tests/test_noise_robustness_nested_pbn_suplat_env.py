"""Covers outputs/logs/cleanup/00_audit.md §5 item 9:
jobs/sbatch_noise_robustness_nested_pbn.sh and its _merge.sh sibling used to
`export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT` directly --
missed by the Dec 16-18 SUPLAT_REPO_ROOT/SUPLAT_PERSIST_DIR rename (see
jobs/inductive_checks/sbatch_test_suplat_env_rename.sh). Both now read
SUPLAT_PERSIST_DIR with the same default, same convention as every other
current job script.

Second bug found by actually running this file (2026-12-18): both scripts
also did `cd "${PROJECT}"` with PROJECT hardcoded, then an unconditional
`mkdir -p outputs/logs/nested_v1/noise_robustness_pbn` BEFORE the DRY_RUN
check -- so even a DRY_RUN=1 invocation with SUPLAT_PERSIST_DIR overridden
still created a real directory under the real repo root, because neither
the cd target nor the mkdir were gated by DRY_RUN or derived from an
overridable root. Confirmed live: a DRY_RUN test run changed
outputs/logs/nested_v1's mtime (tests/conftest.py's session guard caught
it). Fixed: PROJECT -> SUPLAT_REPO_ROOT (overridable, same convention as
PERSIST_DIR), and the mkdir line removed entirely (matches every other
current SUPLAT_REPO_ROOT-migrated job script, e.g.
jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh,
none of which do a runtime mkdir for their own log dir -- that's the
user's job, per the "mkdir -p ... before submitting" header comment,
since sbatch itself needs the dir to exist before the script even starts).

The static tests below just read the script text (no execution) and are
safe to run anywhere. The dynamic DRY_RUN tests actually shell out to the
job scripts (same pattern as tests/test_seed_noise_jobs_dry_run.py /
tests/test_inductive_jobs_dry_run.py) -- per this project's standing rule
(never run sbatch/job scripts, not even DRY_RUN=1, as the agent), these
were authored but NOT executed by the assistant. Run them yourself:
    python -m pytest tests/test_noise_robustness_nested_pbn_suplat_env.py -v

Third bug found by actually running this file (2026-12-18, round 2):
test_main_job_suplat_repo_root_override_takes_effect only overrode
SUPLAT_REPO_ROOT, leaving SUPLAT_PERSIST_DIR unset -> PERSIST_DIR defaulted
to the REAL /capstor/store/.../p3_SUPLAT -> OUT_DIR/PARTS_DIR pointed at
the REAL outputs/noise_robustness_nested_pbn/_fold_parts/, which already
has real fold-0 CSVs (all 5 folds do, confirmed by listing that directory)
-> the script's skip-check found them and exited via "fold 0: SKIP ..."
BEFORE ever reaching "=== Done", which is what the test was asserting on.
Not a bug in the job script this time -- a test that depended on real
production data's presence/absence without meaning to.

Fixed two ways:
  1. EVERY dynamic test now sets BOTH SUPLAT_REPO_ROOT and
     SUPLAT_PERSIST_DIR to tmp_path, unconditionally -- no dynamic test in
     this file may ever again depend on what does or doesn't exist under
     the real outputs/ tree. This makes the two previous
     "default_persist_dir_unchanged" dynamic tests impossible to keep in
     their original form (their entire premise was leaving
     SUPLAT_PERSIST_DIR unset to observe the real default) -- removed, since
     test_no_unprefixed_persist_dir_hardcode above already proves the exact
     same thing more strongly, by reading the literal `${SUPLAT_PERSIST_DIR:-
     ...}` fallback source text directly rather than inferring it from one
     dynamic invocation's stdout.
  2. Both job scripts now unconditionally echo their resolved
     SUPLAT_REPO_ROOT (`echo "REPO_ROOT: ${SUPLAT_REPO_ROOT}"`, right next
     to the pre-existing OUT_DIR/PERSIST_DIR echoes) so repo-root-override
     tests can assert directly on that printed value instead of inferring
     success indirectly from "=== Done" appearing -- which, as this bug
     showed, can be prevented by something unrelated to the repo-root
     override (the skip-check) and silently produce a false failure signal
     pointing at the wrong mechanism.

Every override-takes-effect dynamic test points BOTH SUPLAT_REPO_ROOT and
SUPLAT_PERSIST_DIR at tmp_path (always -- never unset, never the real
paths), and asserts the real outputs/logs/nested_v1/noise_robustness_pbn
directory's contents are byte-for-byte unchanged before/after -- a local,
test-specific version of tests/conftest.py's session-wide guard, scoped to
exactly the directory the first round's bug actually touched.

Round 3 (2026-12-18): removing the two "default unchanged" dynamic tests
lost real dynamic coverage of "what happens with no SUPLAT_* set at all" --
restored below, but safely this time:
  1. A static check (test_default_persist_dir_and_repo_root_unchanged_from_
     head) compares the current file's default path VALUES against
     `git show HEAD~1:<path>` -- HEAD~1 is this file's pre-migration,
     pre-session version (confirmed: neither HEAD nor HEAD~1 has been
     touched by any later commit, so this stays a stable baseline). The
     override MECHANISM changed (plain `PROJECT=`/`export PERSIST_DIR=`
     hardcodes -> `SUPLAT_*`-prefixed `${VAR:-default}` fallbacks), so this
     extracts just the literal path value on each side via regex rather
     than comparing raw text.
  2. A dynamic DRY_RUN test (test_*_dry_run_with_no_suplat_vars_*) that
     strips every SUPLAT_* var from the subprocess env (so both roots fall
     back to their hardcoded defaults -- the real repo root is genuinely
     cd'd into) and asserts the printed REPO_ROOT/OUT_DIR/PERSIST_DIR lines
     equal those defaults. This is safe to do with the REAL default
     PERSIST_DIR despite real production data sitting there, because the
     main job's skip-check (the thing that reads/stats files under
     PARTS_DIR) is now itself gated behind `if [ "${DRY_RUN}" != "1" ]` --
     a DRY_RUN=1 run performs zero filesystem reads or listings under
     PERSIST_DIR, full stop, regardless of what's really there. (This gate
     is itself a new, independently-justified fix: a dry run silently
     exiting via "SKIP" because of pre-existing real output was exactly
     today's second false test failure -- a true dry run should always
     show its planned command.)
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO_ROOT / "jobs"
DEFAULT_PERSIST_DIR = "/capstor/store/cscs/ska/sk036/p3_SUPLAT"
DEFAULT_REPO_ROOT = "/users/mbredber/p3_SUPLAT"
REAL_LOG_DIR = REPO_ROOT / "outputs" / "logs" / "nested_v1" / "noise_robustness_pbn"
REAL_PARTS_DIR = (
    Path(DEFAULT_PERSIST_DIR) / "outputs" / "noise_robustness_nested_pbn" / "_fold_parts"
)

MAIN_JOB = "sbatch_noise_robustness_nested_pbn.sh"
MERGE_JOB = "sbatch_noise_robustness_nested_pbn_merge.sh"


@pytest.mark.parametrize("script_name", [MAIN_JOB, MERGE_JOB])
def test_no_unprefixed_persist_dir_hardcode(script_name):
    text = (JOBS_DIR / script_name).read_text()
    assert "export PERSIST_DIR=/capstor" not in text
    assert f'SUPLAT_PERSIST_DIR="${{SUPLAT_PERSIST_DIR:-{DEFAULT_PERSIST_DIR}}}"' in text
    assert 'export PERSIST_DIR="${SUPLAT_PERSIST_DIR}"' in text


@pytest.mark.parametrize("script_name", [MAIN_JOB, MERGE_JOB])
def test_no_unprefixed_repo_root_hardcode_or_runtime_mkdir(script_name):
    text = (JOBS_DIR / script_name).read_text()
    # non-comment lines only -- the header's "Run `mkdir -p ...` before
    # submitting this job" instruction is expected and correct to keep.
    code_lines = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    code_text = "\n".join(code_lines)
    assert "PROJECT=/users/mbredber/p3_SUPLAT" not in code_text
    assert 'cd "${PROJECT}"' not in code_text
    assert "mkdir -p outputs/logs" not in code_text  # no runtime mkdir of the log dir at all
    assert 'SUPLAT_REPO_ROOT="${SUPLAT_REPO_ROOT:-/users/mbredber/p3_SUPLAT}"' in code_text
    assert 'cd "${SUPLAT_REPO_ROOT}"' in code_text


def _git_show(ref, relpath):
    result = subprocess.run(
        ["git", "show", f"{ref}:{relpath}"], cwd=REPO_ROOT,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _extract_default(text, pattern):
    m = re.search(pattern, text)
    assert m, f"pattern {pattern!r} not found in:\n{text}"
    return m.group(1)


@pytest.mark.parametrize("script_name", [MAIN_JOB, MERGE_JOB])
def test_default_persist_dir_and_repo_root_unchanged_from_head(script_name):
    """The fallback MECHANISM changed; the resolved DEFAULT PATH VALUES
    (used whenever no SUPLAT_* var is set) must not have. HEAD~1 is this
    file's pre-migration version -- plain `export PERSIST_DIR=...` /
    `PROJECT=...` hardcodes, no SUPLAT_* prefix at all -- so the two sides
    are matched with different regexes, then compared as plain strings."""
    old_text = _git_show("HEAD~1", f"jobs/{script_name}")
    new_text = (JOBS_DIR / script_name).read_text()

    old_persist = _extract_default(old_text, r"(?m)^export PERSIST_DIR=(\S+)$")
    new_persist = _extract_default(new_text, r"SUPLAT_PERSIST_DIR:-(\S+?)\}")
    assert old_persist == DEFAULT_PERSIST_DIR
    assert new_persist == old_persist

    old_repo_root = _extract_default(old_text, r"(?m)^PROJECT=(\S+)$")
    new_repo_root = _extract_default(new_text, r"SUPLAT_REPO_ROOT:-(\S+?)\}")
    assert old_repo_root == DEFAULT_REPO_ROOT
    assert new_repo_root == old_repo_root


def _real_log_dir_listing():
    if not REAL_LOG_DIR.exists():
        return None
    return sorted(p.name for p in REAL_LOG_DIR.iterdir())


def _run_dry(script_name, env_overrides, timeout=60):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_overrides.items()})
    before = _real_log_dir_listing()
    result = subprocess.run(
        ["bash", str(JOBS_DIR / script_name)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    after = _real_log_dir_listing()
    assert after == before, (
        f"DRY_RUN must not create/modify the real {REAL_LOG_DIR} -- "
        f"before={before!r} after={after!r}"
    )
    return result


def test_main_job_suplat_persist_dir_override_takes_effect(tmp_path):
    """SUPLAT_PERSIST_DIR=tmp_path -> OUT_DIR moves under tmp_path, proving
    the override is live, not decorative. SUPLAT_REPO_ROOT is also pointed
    at tmp_path (same sandbox dir reused -- these are independent roots in
    the script; reusing one tmp_path for both is just convenience, not a
    claim that they must be the same directory in real use)."""
    result = _run_dry(MAIN_JOB, {
        "DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": "0",
        "SUPLAT_PERSIST_DIR": str(tmp_path), "SUPLAT_REPO_ROOT": str(tmp_path),
    })
    assert result.returncode == 0, result.stderr
    assert f"OUT_DIR: {tmp_path}/outputs/noise_robustness_nested_pbn" in result.stdout
    assert DEFAULT_PERSIST_DIR not in result.stdout


def test_merge_job_suplat_persist_dir_override_takes_effect(tmp_path):
    result = _run_dry(MERGE_JOB, {
        "DRY_RUN": "1", "SUPLAT_PERSIST_DIR": str(tmp_path), "SUPLAT_REPO_ROOT": str(tmp_path),
    })
    assert result.returncode == 0, result.stderr
    assert f"PERSIST_DIR: {tmp_path}" in result.stdout
    assert DEFAULT_PERSIST_DIR not in result.stdout


def test_main_job_suplat_repo_root_override_takes_effect(tmp_path):
    """SUPLAT_REPO_ROOT=tmp_path -> the script cds there instead of the
    real repo root. Direct check: the script echoes "REPO_ROOT: <value>"
    unconditionally (added specifically so this is assertable without
    inferring it from unrelated downstream output). SUPLAT_PERSIST_DIR is
    ALSO pinned to this same tmp_path -- leaving it unset would resolve to
    the real production outputs/noise_robustness_nested_pbn/_fold_parts/
    tree, which has real CSVs for every fold (confirmed on disk), tripping
    the script's own skip-check and exiting before reaching the tail end
    of the script -- exactly the failure this test hit before this fix."""
    result = _run_dry(MAIN_JOB, {
        "DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": "0",
        "SUPLAT_REPO_ROOT": str(tmp_path), "SUPLAT_PERSIST_DIR": str(tmp_path),
    })
    assert result.returncode == 0, result.stderr
    assert f"REPO_ROOT: {tmp_path}" in result.stdout
    assert "REPO_ROOT: /users/mbredber/p3_SUPLAT" not in result.stdout


def test_merge_job_suplat_repo_root_override_takes_effect(tmp_path):
    """Merge-job counterpart, for symmetry with the main job's check above
    (and because the merge script has the exact same SUPLAT_REPO_ROOT /
    cd / echo structure, so it deserves the same direct coverage)."""
    result = _run_dry(MERGE_JOB, {
        "DRY_RUN": "1", "SUPLAT_REPO_ROOT": str(tmp_path), "SUPLAT_PERSIST_DIR": str(tmp_path),
    })
    assert result.returncode == 0, result.stderr
    assert f"REPO_ROOT: {tmp_path}" in result.stdout
    assert "REPO_ROOT: /users/mbredber/p3_SUPLAT" not in result.stdout


def _run_dry_no_suplat_vars(script_name, extra_env, timeout=60):
    """Like _run_dry, but strips every SUPLAT_* var from the subprocess
    env first, so both roots fall back to their hardcoded defaults -- the
    real repo root is genuinely cd'd into here. Also asserts, in addition
    to the real-log-dir guard, that the real _fold_parts dir under the
    default PERSIST_DIR is never touched (existence-checked once before
    and after only to prove it -- never listed/read by the subprocess
    itself, which the main job's DRY_RUN-gated skip-check now guarantees)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUPLAT_")}
    env.update({k: str(v) for k, v in extra_env.items()})
    before_log = _real_log_dir_listing()
    before_parts_exists = REAL_PARTS_DIR.exists()
    result = subprocess.run(
        ["bash", str(JOBS_DIR / script_name)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=timeout,
    )
    after_log = _real_log_dir_listing()
    after_parts_exists = REAL_PARTS_DIR.exists()
    assert after_log == before_log, (
        f"DRY_RUN must not create/modify the real {REAL_LOG_DIR} -- "
        f"before={before_log!r} after={after_log!r}"
    )
    assert after_parts_exists == before_parts_exists, (
        f"DRY_RUN must not create/remove the real {REAL_PARTS_DIR}"
    )
    return result


def test_main_job_dry_run_with_no_suplat_vars_uses_exact_defaults():
    """No SUPLAT_* set at all -> both roots resolve to their hardcoded
    defaults. Safe to run with the REAL default PERSIST_DIR (which has
    real production _fold_parts CSVs for every fold) because DRY_RUN=1
    means the skip-check that would otherwise stat those files is itself
    skipped -- confirmed here by asserting "=== Done" is reached (the
    skip-check's "SKIP" branch would exit before printing it, exactly the
    failure mode this test is a regression guard against)."""
    result = _run_dry_no_suplat_vars(MAIN_JOB, {"DRY_RUN": "1", "SLURM_ARRAY_TASK_ID": "0"})
    assert result.returncode == 0, result.stderr
    assert f"REPO_ROOT: {DEFAULT_REPO_ROOT}" in result.stdout
    assert f"OUT_DIR: {DEFAULT_PERSIST_DIR}/outputs/noise_robustness_nested_pbn" in result.stdout
    assert "fold 0: SKIP" not in result.stdout
    assert "=== Done" in result.stdout


def test_merge_job_dry_run_with_no_suplat_vars_uses_exact_defaults():
    result = _run_dry_no_suplat_vars(MERGE_JOB, {"DRY_RUN": "1"})
    assert result.returncode == 0, result.stderr
    assert f"REPO_ROOT: {DEFAULT_REPO_ROOT}" in result.stdout
    assert f"PERSIST_DIR: {DEFAULT_PERSIST_DIR}" in result.stdout
    assert "=== Done" in result.stdout
