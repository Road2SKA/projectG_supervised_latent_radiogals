"""Regression test for the bug that failed job 5556051
(jobs/byol_hyperparameter_tuning/sbatch_fix_nested_v1_index_files.sh):
its RUN_NAME -> f-value regex (`_f([0-9.]+)$`) required the run directory
name to END in the f-value, so it hard-errored on
"..._sw0.05_f0.05_labelfix" (the 2026-12-07 early-stop-contamination fix's
new backbone dirs, which append "_labelfix"). Fixed to
`_f([0-9.]+)(_labelfix)?$`.

The script hardcodes PERSIST_DIR to the real store path (same convention
as every other job script in this repo -- `export PERSIST_DIR=...` at the
top, not read from the environment), so this exercises the REAL script
via DRY_RUN=1 (safe -- never touches disk) against the REAL
outputs/byol_runs_nested_v1/byol_runs/ tree, which already contains both
plain and "_labelfix"-suffixed run names -- exactly the mix that broke
job 5556051.
"""
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "byol_hyperparameter_tuning" / "sbatch_fix_nested_v1_index_files.sh"

# Mirrors the script's own regex exactly -- a plain Python-side check that
# the PATTERN ITSELF (not just this one script's current behaviour) parses
# an f-value correctly whether or not a trailing _labelfix is present.
_F_RE = re.compile(r"_f([0-9.]+)(_labelfix)?$")


def test_f_regex_parses_labelfix_suffixed_and_plain_names_identically():
    for name, expected_f in [
        ("cfgA_sw0.05_f0.05_labelfix", "0.05"),
        ("cfgA_sw0.05_f0.05", "0.05"),
        ("pd128_qext_v1_wd1e-3_lrconst_sw0.1_f1_labelfix", "1"),
        ("pd128_qext_v1_wd1e-3_lrconst_sw0.1_f1", "1"),
    ]:
        m = _F_RE.search(name)
        assert m, f"regex failed to match {name!r}"
        assert m.group(1) == expected_f, f"{name!r}: got f={m.group(1)!r}, want {expected_f!r}"


def test_f_regex_still_rejects_genuinely_unparseable_names():
    assert _F_RE.search("cfgA_nonsense_name") is None
    assert _F_RE.search("cfgA_nonsense_name_labelfix") is None


def _run_dry():
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    result = subprocess.run(
        ["bash", str(SCRIPT)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=120,
    )
    return result


def test_real_script_dry_run_handles_the_real_mixed_tree_without_erroring():
    """End-to-end: the real tree under outputs/byol_runs_nested_v1/byol_runs/
    already contains both plain (e.g. ..._sw0.05_f1) and _labelfix
    (..._sw0.05_f1_labelfix) run names side by side -- exactly the
    situation that crashed job 5556051 partway through. DRY_RUN=1 must get
    through the WHOLE tree with no "could not parse f" error, and every
    _labelfix entry must resolve to either a real copy plan (f=<value>:)
    or a SKIP -- never an ERROR line -- confirming the regex parses it
    either way, regardless of whether the fix has already been applied to
    this particular run on disk (it may have been, by the time this test
    runs -- that's success, not a reason to fail this check)."""
    result = _run_dry()

    assert result.returncode == 0, (
        f"exited {result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr}"
    )
    assert "could not parse f out of run name" not in result.stderr

    labelfix_lines = [l for l in result.stdout.splitlines() if "_labelfix" in l]
    assert labelfix_lines, "expected at least one _labelfix entry in the real tree"
    assert all(
        re.search(r"_labelfix fold=\d+ f=[\d.]+:$", l) or "SKIP (train_index.npy already exists)" in l
        for l in labelfix_lines
    ), f"expected every _labelfix line to be a copy-plan or SKIP, found an unexpected form: {labelfix_lines}"
