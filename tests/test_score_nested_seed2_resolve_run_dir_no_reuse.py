"""Post-incident check (outputs/logs/inductive/03_post_incident_checks.md,
check 2): confirms that adding --no-reuse / the --no-timestamp direct-path
fallback to scripts/hyperparameter_sweep/score_nested_seed2.py's
resolve_run_dir() left its TRANSDUCTIVE behaviour (no_reuse=False, the only
mode origin/cross_val ever had) byte-for-byte identical to origin -- for
every one of the 32 real grid configs, against the REAL outputs/grid_byol
sweep root, without fitting/scoring anything (no classifier is ever
touched; resolve_run_dir is a pure path lookup).

ALSO covers the stage-3 bug fix (outputs/logs/inductive/04_stage3_bugfix.md):
the --no-timestamp fallback itself was wrong (returned runs_root/run_name,
not train_byol.py's real runs_root/run_name/data_seed_<N>/training_seed_<N>),
silently [SKIP]ping every inductive-grid config -- see the tests below the
no_reuse ones. The real-tree tests above are unaffected by this bug or its
fix: the real outputs/grid_byol/byol_runs/ tree has no --no-timestamp
entries at all today, so that fallback path was never exercised by them.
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


# ── stage-3 bug fix (outputs/logs/inductive/04_stage3_bugfix.md): the
# ── --no-timestamp fallback used to return runs_root/run_name directly,
# ── but train_byol.py:331 actually writes --no-timestamp runs to
# ── runs_root/run_name/data_seed_<N>/training_seed_<N> -- every config
# ── silently [SKIP]ped, producing a header-only CSV with exit 0. ─────────

def test_resolve_run_dir_finds_the_real_no_timestamp_layout(tmp_path):
    """Unit test, no real data needed: builds a temporary tree matching
    train_byol.py's REAL --no-timestamp OUTPUT_DIR convention --
    runs_root/run_name/data_seed_<N>/training_seed_<N>/cross_val_<fold>/data/byol/...
    -- NOT runs_root/run_name directly (the bug) -- confirms
    resolve_run_dir() AND fold_is_ready() both find it."""
    run_name = "fake_v1_config"
    fold = 0
    byol_dir = (tmp_path / run_name / f"data_seed_{current.DATA_SEED}"
                / f"training_seed_{current.TRAINING_SEED}" / f"cross_val_{fold}" / "data" / "byol")
    byol_dir.mkdir(parents=True)
    for fname in ("train_index.npy", "labelled_train_encodings.npy", "labelled_train_projections.npy"):
        (byol_dir / fname).touch()

    resolved = current.resolve_run_dir(run_name, tmp_path, no_reuse=True)
    expected = tmp_path / run_name / f"data_seed_{current.DATA_SEED}" / f"training_seed_{current.TRAINING_SEED}"
    assert resolved == expected
    assert current.fold_is_ready(resolved, fold)


def test_resolve_run_dir_rejects_the_old_broken_layout(tmp_path):
    """The OLD (buggy) fallback path -- runs_root/run_name directly, with
    no data_seed_<N>/training_seed_<N> nesting -- must NOT resolve, even
    though something exists there, confirming the fix isn't accidentally
    permissive about the wrong layout too."""
    run_name = "fake_v1_config"
    old_broken_path = tmp_path / run_name
    old_broken_path.mkdir(parents=True)
    (old_broken_path / "some_file.txt").touch()

    resolved = current.resolve_run_dir(run_name, tmp_path, no_reuse=True)
    assert resolved is None


INDUCTIVE_SWEEP_ROOT = REPO_ROOT / "outputs" / "inductive" / "grid_byol"

pytestmark_inductive = pytest.mark.skipif(
    not (INDUCTIVE_SWEEP_ROOT / "byol_runs").is_dir(),
    reason=f"real inductive sweep root not found under {INDUCTIVE_SWEEP_ROOT}")


def test_expect_configs_exits_nonzero_on_shortfall(tmp_path, monkeypatch):
    """--expect-configs N with an EMPTY --sweep-root (every config's
    resolve_run_dir() returns None, so the inner loop -- and every real
    classifier fit -- never runs at all) must exit non-zero, after still
    writing the (header-only) scores_full.csv/lr_encoder_f1_table.csv --
    cheap to test without any real embeddings."""
    empty_runs_root = tmp_path / "sweep"
    (empty_runs_root / "byol_runs").mkdir(parents=True)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", [
        "score_nested_seed2.py",
        "--sweep-root", str(empty_runs_root),
        "--folds", "0",
        "--no-reuse",
        "--expect-configs", "1",
        "--out-dir", str(out_dir),
    ])
    with pytest.raises(SystemExit) as exc_info:
        current.main()
    assert exc_info.value.code != 0
    # still wrote whatever WAS computed (header-only, zero rows) -- fail
    # loudly is about the exit code, not suppressing partial output.
    assert (out_dir / "lr_encoder_f1_table.csv").is_file()
    assert (out_dir / "scores_full.csv").is_file()


def test_expect_configs_none_default_does_not_exit_nonzero(tmp_path, monkeypatch):
    """Default (no --expect-configs): unchanged transductive behaviour --
    a fully-empty sweep root must NOT be treated as an error."""
    empty_runs_root = tmp_path / "sweep"
    (empty_runs_root / "byol_runs").mkdir(parents=True)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", [
        "score_nested_seed2.py",
        "--sweep-root", str(empty_runs_root),
        "--folds", "0",
        "--no-reuse",
        "--out-dir", str(out_dir),
    ])
    current.main()  # must NOT raise SystemExit


@pytestmark_inductive
def test_integration_score_real_inductive_grid_into_scratch_dir(tmp_path):
    """Runs the REAL score_nested_seed2.py against the REAL trained
    inductive grid (outputs/inductive/grid_byol) with a SCRATCH --out-dir
    (tmp_path -- never the chain's own outputs/inductive/grid_byol/selection/)
    -- asserts exactly 16 scored rows for fold 0 in lr_encoder_f1_table.csv,
    i.e. every one of the 16 v1 configs actually resolved and scored. A
    real check against the real trained grid, without touching the
    chain's own output files."""
    import csv
    import subprocess
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "hyperparameter_sweep" / "score_nested_seed2.py"),
         "--sweep-root", str(INDUCTIVE_SWEEP_ROOT),
         "--folds", "0",
         "--no-reuse",
         "--expect-configs", "16",
         "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=1200,
    )
    assert result.returncode == 0, (
        f"score_nested_seed2.py failed (exit {result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")

    table_path = tmp_path / "lr_encoder_f1_table.csv"
    assert table_path.is_file()
    with open(table_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16, f"expected 16 scored configs for fold 0, got {len(rows)}: {rows}"
    assert all(row["fold_0"] not in ("", None) for row in rows), (
        "every one of the 16 rows must have an actual fold_0 F1 value, not just a row")
