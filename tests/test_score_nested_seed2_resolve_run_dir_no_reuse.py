"""Post-incident check (outputs/logs/inductive/03_post_incident_checks.md,
check 2): confirms that adding --no-reuse / the --no-timestamp direct-path
fallback to scripts/hyperparameter_sweep/score_nested_seed2.py's
resolve_run_dir() left its TRANSDUCTIVE behaviour (no_reuse=False, the only
mode origin/cross_val ever had) byte-for-byte identical to origin -- for
every one of the 32 real grid configs, against the REAL outputs/grid_byol
sweep root, without fitting/scoring anything (no classifier is ever
touched; resolve_run_dir is a pure path lookup).
"""
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hyperparameter_sweep"))
import score_nested_seed2 as current  # noqa: E402

REAL_SWEEP_ROOT = REPO_ROOT / "outputs" / "grid_byol"
REAL_RUNS_ROOT = REAL_SWEEP_ROOT / "byol_runs"

pytestmark = pytest.mark.skipif(
    not REAL_SWEEP_ROOT.is_dir(),
    reason=f"real sweep root not found under {REAL_SWEEP_ROOT} (no PERSIST_DIR mount?)")


def _load_origin_module():
    """Execs origin/cross_val's version of score_nested_seed2.py in an
    isolated namespace (module-level code is pure constant/function
    definitions, no side effects -- verified by inspection; __name__ is
    deliberately NOT "__main__", so main() never runs)."""
    import subprocess
    result = subprocess.run(
        ["git", "show", "origin/cross_val:scripts/hyperparameter_sweep/score_nested_seed2.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"git show failed: {result.stderr}"
    mod = types.ModuleType("score_nested_seed2_origin")
    mod.__file__ = "origin/cross_val:scripts/hyperparameter_sweep/score_nested_seed2.py"
    exec(compile(result.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def origin():
    return _load_origin_module()


def test_origin_has_no_no_reuse_param(origin):
    """Sanity check that we're really diffing against the pre-change
    version (no_reuse didn't exist in origin at all)."""
    import inspect
    assert "no_reuse" not in inspect.signature(origin.resolve_run_dir).parameters


def test_resolve_run_dir_identical_for_every_config_against_real_tree(origin):
    """For every one of the 32 real grid configs, current.resolve_run_dir(
    name, REAL_RUNS_ROOT) [no_reuse=False, the default -- origin's only
    mode] must equal origin.resolve_run_dir(name, REAL_RUNS_ROOT) exactly,
    against the REAL on-disk tree (currently empty of untimestamped grid
    run dirs -- archived into tuningview/ -- except the one reused
    production backbone, which both versions resolve identically via the
    SAME PROD_BACKBONE_DIR special case)."""
    configs = current.all_configs()
    assert len(configs) == 32
    mismatches = []
    for name in sorted(configs):
        got = current.resolve_run_dir(name, REAL_RUNS_ROOT, no_reuse=False)
        want = origin.resolve_run_dir(name, REAL_RUNS_ROOT)
        if got != want:
            mismatches.append((name, got, want))
    assert not mismatches, f"resolve_run_dir diverged from origin for: {mismatches}"


def test_reused_config_resolves_to_prod_backbone_dir_in_both(origin):
    """The one config with a real on-disk hit today -- confirms the
    comparison above isn't vacuously "both None for everything"."""
    name = current.REUSED_RUN_NAME
    got = current.resolve_run_dir(name, REAL_RUNS_ROOT, no_reuse=False)
    want = origin.resolve_run_dir(name, REAL_RUNS_ROOT)
    assert got == want == current.PROD_BACKBONE_DIR
    assert current.PROD_BACKBONE_DIR.is_dir(), (
        "expected the reused production backbone directory to exist on disk "
        "for this check to be non-vacuous")


def test_no_reuse_true_changes_only_the_reused_config(origin):
    """no_reuse=True must diverge from origin ONLY for REUSED_RUN_NAME
    (which no longer gets the PROD_BACKBONE_DIR substitution) -- every
    other config's resolution is untouched by the flag."""
    configs = current.all_configs()
    for name in sorted(configs):
        got = current.resolve_run_dir(name, REAL_RUNS_ROOT, no_reuse=True)
        want = origin.resolve_run_dir(name, REAL_RUNS_ROOT)
        if name == current.REUSED_RUN_NAME:
            assert got != want or not REAL_RUNS_ROOT.glob(f"{name}_*"), (
                "no_reuse=True should stop resolving the reused config via "
                "PROD_BACKBONE_DIR (it should fall through to the empty glob/"
                "direct-path check instead, currently None on this tree)")
        else:
            assert got == want, f"no_reuse=True changed non-reused config {name!r}'s resolution"
