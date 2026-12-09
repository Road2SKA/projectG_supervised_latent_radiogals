"""DRY_RUN smoke test for jobs/sbatch_grid_heads_nested_seed2_v1.sh -- the
v1-restricted (VICReg-ON only) sibling of
jobs/sbatch_grid_heads_nested_seed2.sh. Same 432-config x 5-fold grid, but
each fold's --run-dir must come from select_v1_nested_seed2.py's
selection_v1_fold<i>.json instead of score_nested_seed2.py's
selection_fold<i>.json, and must land under the NEW
outputs/grids_nested_seed2/heads_v1 tree, never the original
outputs/grids_nested_seed2/heads/ -- heads_v1/ is a SIBLING under the same
grids_nested_seed2/ root (not a separate grids_nested_seed2_v1/ tree)
because train_head.py's --out-dir allowed_roots guard only whitelists a
fixed set of top-level trees, grids_nested_seed2_v1 not among them (the
original version of this job pointed at grids_nested_seed2_v1/heads and
every one of its 2160 runs failed immediately with that guard's sys.exit --
see jobs/sbatch_grid_heads_nested_seed2_v1.sh's current GRID_DIR).

Script itself moved to jobs/_archive/ (2026-12-08 job-script archiving
pass) -- superseded by jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh, which
reruns the identical grid against precise-BN-recalibrated backbones. Kept
running (not skipped) since the resolution logic this test exercises is
still correct and the data it reads (grid_byol/selection/,
grid_byol/tuningview/) was not archived.

Only ever sets DRY_RUN=1, which makes the script print every train_head.py
command (and the --run-dir it resolved per fold) without running python or
touching disk -- safe to run on the login node. Resumability (SKIP if
val_metrics.json already exists) is checked the same way as
tests/test_grid_heads_nested_seed2_dry_run.py: [CMD] + SKIP combos together.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "_archive" / "sbatch_grid_heads_nested_seed2_v1.sh"
SCORING_DIR = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/grid_byol/selection")
N_ARRAY_TASKS = 8
EXPECTED_TOTAL_COMBOS = 2160
FOLDS = [0, 1, 2, 3, 4]
SKIP_RE = re.compile(r"^\[task \d+\] (?P<name>\S+) fold=(?P<fold>\d+)  SKIP \(")
RESOLVED_RUN_DIR_RE = re.compile(r"^fold (?P<fold>\d+): selected_config=\S+  run-dir=(?P<run_dir>\S+)$")


def _run_dry(task_id):
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = str(task_id)
    result = subprocess.run(
        ["bash", str(SCRIPT)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, (
        f"task {task_id} exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result.stdout


@pytest.fixture(scope="module")
def all_output():
    cmd_lines = []
    skipped = set()
    resolved_run_dirs = {}  # fold -> set of run-dirs seen across all 8 tasks
    for i in range(N_ARRAY_TASKS):
        stdout = _run_dry(i)
        for line in stdout.splitlines():
            if line.startswith("[CMD] "):
                cmd_lines.append(line[len("[CMD] "):])
            else:
                m = SKIP_RE.match(line)
                if m:
                    skipped.add((m.group("name"), int(m.group("fold"))))
                    continue
                m = RESOLVED_RUN_DIR_RE.match(line)
                if m:
                    fold = int(m.group("fold"))
                    resolved_run_dirs.setdefault(fold, set()).add(m.group("run_dir"))
    return cmd_lines, skipped, resolved_run_dirs


@pytest.fixture(scope="module")
def all_cmd_lines(all_output):
    return all_output[0]


@pytest.fixture(scope="module")
def resolved_run_dirs(all_output):
    return all_output[2]


@pytest.fixture(scope="module")
def expected_run_dir_per_fold():
    """fold -> expected --run-dir. Reorg (2026-12-08): the 5 tuning-view
    backbones (one per fold) were consolidated into
    outputs/grid_byol/tuningview/fold<N>/ -- independence here now comes
    from checking selection_v1_fold<i>.json's own selected_config is
    non-empty and tagged vicreg_on_v1_configs, not from re-deriving a
    SEPARATE glob/PROD_BACKBONE_DIR path (that old mechanism has no live
    sweep data to glob against any more -- the sweep's other 31 configs
    are archived; see claude/archive_plan.md)."""
    expected = {}
    for fold in FOLDS:
        with open(SCORING_DIR / f"selection_v1_fold{fold}.json") as fh:
            sel = json.load(fh)
        assert sel["restricted_to"] == "vicreg_on_v1_configs"
        assert sel["selected_config"]
        expected[fold] = (
            f"/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/grid_byol/tuningview/fold{fold}"
        )
    return expected


def test_script_exists():
    assert SCRIPT.is_file()


def test_gives_2160_unique_combos_between_cmd_and_skip(all_output):
    cmd_lines, skipped, _ = all_output
    cmd_combos = set()
    for cmd in cmd_lines:
        tokens = cmd.split()
        out_dir = Path(tokens[tokens.index("--out-dir") + 1])
        cmd_combos.add((out_dir.parent.name, int(out_dir.name.split("_")[1])))

    assert len(cmd_lines) == len(set(cmd_lines)), "duplicate [CMD] lines"
    assert len(cmd_combos) == len(cmd_lines), "duplicate (config, fold) combos among [CMD] lines"
    assert cmd_combos.isdisjoint(skipped), "a combo is both run and skipped"
    assert len(cmd_combos | skipped) == EXPECTED_TOTAL_COMBOS


def test_every_run_writes_under_the_new_v1_grid_tree(all_cmd_lines):
    for cmd in all_cmd_lines:
        tokens = cmd.split()
        out_dir = Path(tokens[tokens.index("--out-dir") + 1])
        assert "grids_nested_seed2/heads_v1/" in str(out_dir) + "/"
        # must NOT land in the original (unrestricted) heads/ tree -- check
        # the literal path component, not a substring (heads_v1 contains
        # "heads" as a prefix, so a bare substring check would false-pass).
        assert "/grids_nested_seed2/heads/" not in str(out_dir) + "/"


def test_every_run_uses_tuning_mode_f1_seed1_never_eval_test(all_cmd_lines):
    for cmd in all_cmd_lines:
        assert "--split-mode tuning" in cmd
        assert "--f 1" in cmd
        assert "--seed 1" in cmd
        assert "--eval-test" not in cmd


def test_covers_all_432_configs_x_5_folds(all_output):
    cmd_lines, skipped, _ = all_output
    combos = set(skipped)
    for cmd in cmd_lines:
        tokens = cmd.split()
        out_dir = Path(tokens[tokens.index("--out-dir") + 1])
        combos.add((out_dir.parent.name, int(out_dir.name.split("_")[1])))

    config_names = {c for c, _ in combos}
    folds = {f for _, f in combos}
    assert len(combos) == EXPECTED_TOTAL_COMBOS
    assert len(config_names) == 432
    assert folds == set(range(5))


def test_each_folds_run_dir_is_its_own_v1_selected_sw0_backbone(
        all_cmd_lines, resolved_run_dirs, expected_run_dir_per_fold):
    # Prefer the per-task "fold <i>: selected_config=... run-dir=..." line,
    # which is printed ONCE PER FOLD unconditionally (before the per-config
    # CMD/SKIP loop) -- unlike --run-dir on a [CMD] line, it's still present
    # even when every (config, fold) combo is already complete and every
    # line is a SKIP (e.g. once the real, non-dry job has fully finished --
    # see tests/test_train_final_backbones_nested_seed2_v1_dry_run.py's
    # fix for the same underlying lesson: don't assert on [CMD]-only output
    # from a resumable script that may legitimately have nothing left to run).
    assert set(resolved_run_dirs) == set(FOLDS)
    for fold in FOLDS:
        assert resolved_run_dirs[fold] == {expected_run_dir_per_fold[fold]}, (
            f"fold {fold}: expected {expected_run_dir_per_fold[fold]}, got {resolved_run_dirs[fold]}")

    # Belt-and-suspenders: whenever a [CMD] line DOES exist (not yet run),
    # its own --run-dir must also match --out-dir's fold and the same
    # expected backbone. Reorg (2026-12-08): run-dir is now
    # grid_byol/tuningview/fold<N> directly (no trailing /cross_val_<N> --
    # that per-fold split already lives in the directory name itself).
    for cmd in all_cmd_lines:
        tokens = cmd.split()
        run_dir = tokens[tokens.index("--run-dir") + 1]
        out_dir = tokens[tokens.index("--out-dir") + 1]
        fold = int(Path(out_dir).name.split("_")[1])
        assert run_dir.endswith(f"/fold{fold}"), (
            f"run-dir {run_dir} does not end in its own fold's tuningview/fold{fold}")
        assert run_dir == expected_run_dir_per_fold[fold]


def test_smoke_one_gives_exactly_one_run():
    # "Exactly one run" means exactly one (config, fold) COMBO -- either a
    # [CMD] (not yet run) or a SKIP (val_metrics.json already exists for
    # real, from an actual prior submission of this job -- resumability is
    # by design, see the script's own header comment). A bare len(cmd_lines)
    # == 1 assertion would be a false positive/negative against legitimate
    # real progress on disk, same lesson as
    # tests/test_train_final_backbones_nested_seed2_v1_dry_run.py's fix.
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SMOKE_ONE"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = "5"
    result = subprocess.run(["bash", str(SCRIPT)], cwd=REPO_ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    cmd_lines = [l for l in result.stdout.splitlines() if l.startswith("[CMD] ")]
    skip_lines = [l for l in result.stdout.splitlines() if SKIP_RE.match(l)]
    assert len(cmd_lines) + len(skip_lines) == 1
    assert len(cmd_lines) <= 1 and len(skip_lines) <= 1
