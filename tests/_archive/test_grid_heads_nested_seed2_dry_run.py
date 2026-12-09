"""DRY_RUN smoke test for jobs/sbatch_grid_heads_nested_seed2.sh: the
432-config (head x input x batch x scheduler x aug x lr x wd) nested-CV
seed-2 TUNING heads grid, x 5 outer folds = 2160 runs, split across 8
SLURM array tasks.

Only ever sets DRY_RUN=1, which makes the script print every
train_head.py command (and the --run-dir it resolved per fold) without
running python or touching disk -- safe to run on the login node.

The script is resumable (skips a (config, fold) whose val_metrics.json
already exists, even under DRY_RUN), so "2160 unique runs" is checked as
[CMD] lines + SKIP lines together, not [CMD] lines alone -- same reasoning
as tests/test_grid_supervised_nested_seed2_dry_run.py.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "_archive" / "sbatch_grid_heads_nested_seed2.sh"
SCORING_DIR = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/grid_byol/selection")
SWEEP_RUNS_ROOT = Path(
    "/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/hyperparameter_tuning_nested_seed2/byol_runs"
)
N_ARRAY_TASKS = 8
EXPECTED_TOTAL_COMBOS = 2160
FOLDS = [0, 1, 2, 3, 4]
SKIP_RE = re.compile(r"^\[task \d+\] (?P<name>\S+) fold=(?P<fold>\d+)  SKIP \(")

# sbatch_grid_heads_nested_seed2.sh is the ORIGINAL, never-finished,
# all-32-config heads grid (superseded by the v1-restricted sibling before
# it ever completed -- its own output tree, grids_nested_seed2/heads/, was
# empty debris and removed in the 2026-12-08 outputs/ reorg). It still
# resolves each fold's --run-dir via a glob against the 32-config BYOL
# sweep tree, which that same reorg archived (consolidated into
# grid_byol/tuningview/ + outputs/_archive/grid_byol_sweep_other_configs/)
# -- so this DEAD script's DRY_RUN can no longer succeed, and never will
# again (it will never be resubmitted). Skip this whole module rather than
# leave a permanently-failing test for permanently-archived data; see
# claude/archive_plan.md. The job script itself was also moved into
# jobs/_archive/ (2026-12-08 job-script archiving pass) for the same reason.
pytestmark = pytest.mark.skipif(
    not SWEEP_RUNS_ROOT.is_dir(),
    reason="sweep tree archived in the 2026-12-08 outputs/ reorg -- this script is dead/superseded",
)


def _run_dry(task_id):
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = str(task_id)
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"task {task_id} exited {result.returncode}\nstdout:\n{result.stdout}"
        f"\nstderr:\n{result.stderr}"
    )
    return result.stdout


@pytest.fixture(scope="module")
def all_output():
    cmd_lines = []
    skipped = set()
    for i in range(N_ARRAY_TASKS):
        stdout = _run_dry(i)
        for line in stdout.splitlines():
            if line.startswith("[CMD] "):
                cmd_lines.append(line[len("[CMD] "):])
            else:
                m = SKIP_RE.match(line)
                if m:
                    skipped.add((m.group("name"), int(m.group("fold"))))
    return cmd_lines, skipped


@pytest.fixture(scope="module")
def all_cmd_lines(all_output):
    return all_output[0]


@pytest.fixture(scope="module")
def expected_run_dir_per_fold():
    """fold -> expected --run-dir, independently derived from
    selection_fold<i>.json (NOT by re-running the job script's own
    resolution logic) -- a correctness check, not a tautology."""
    expected = {}
    for fold in FOLDS:
        with open(SCORING_DIR / f"selection_fold{fold}.json") as fh:
            selected = json.load(fh)["selected_config"]
        if selected == "pd128_qext_v1_wd1e-3_lrconst":
            base = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/byol_runs/"
                        "pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2")
        else:
            runs_root = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/"
                             "hyperparameter_tuning_nested_seed2/byol_runs")
            candidates = sorted(runs_root.glob(f"{selected}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
            assert candidates, f"no run dir found for fold {fold}'s selected config {selected}"
            base = candidates[0]
        expected[fold] = str(base / f"cross_val_{fold}")
    return expected


def test_script_exists():
    assert SCRIPT.is_file()


def test_gives_2160_unique_combos_between_cmd_and_skip(all_output):
    cmd_lines, skipped = all_output
    cmd_combos = set()
    for cmd in cmd_lines:
        tokens = cmd.split()
        out_dir = Path(tokens[tokens.index("--out-dir") + 1])
        cmd_combos.add((out_dir.parent.name, int(out_dir.name.split("_")[1])))

    assert len(cmd_lines) == len(set(cmd_lines)), "duplicate [CMD] lines"
    assert len(cmd_combos) == len(cmd_lines), "duplicate (config, fold) combos among [CMD] lines"
    assert cmd_combos.isdisjoint(skipped), "a combo is both run and skipped"
    assert len(cmd_combos | skipped) == EXPECTED_TOTAL_COMBOS


def test_every_run_uses_tuning_mode_f1_seed1_never_eval_test(all_cmd_lines):
    for cmd in all_cmd_lines:
        assert "--split-mode tuning" in cmd
        assert "--f 1" in cmd
        assert "--seed 1" in cmd
        assert "--eval-test" not in cmd


def test_covers_all_432_configs_x_5_folds(all_output):
    cmd_lines, skipped = all_output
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


def test_each_folds_run_dir_is_its_own_selected_sw0_backbone(all_cmd_lines, expected_run_dir_per_fold):
    """For every run, --run-dir must match the --out-dir's fold_<i> suffix
    AND equal that fold's own selected_config backbone -- not fold 0's, not
    the production backbone unless that fold actually selected it."""
    seen_per_fold = {}
    for cmd in all_cmd_lines:
        tokens = cmd.split()
        run_dir = tokens[tokens.index("--run-dir") + 1]
        out_dir = tokens[tokens.index("--out-dir") + 1]
        fold = int(Path(out_dir).name.split("_")[1])
        assert run_dir.endswith(f"/cross_val_{fold}"), (
            f"run-dir {run_dir} does not end in its own fold's cross_val_{fold}")
        seen_per_fold.setdefault(fold, set()).add(run_dir)

    assert set(seen_per_fold) == set(FOLDS)
    for fold in FOLDS:
        # exactly one run-dir used for this fold, across all 432 configs
        assert seen_per_fold[fold] == {expected_run_dir_per_fold[fold]}, (
            f"fold {fold}: expected {expected_run_dir_per_fold[fold]}, got {seen_per_fold[fold]}")


def test_smoke_one_gives_exactly_one_run():
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SMOKE_ONE"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = "5"
    result = subprocess.run(["bash", str(SCRIPT)], cwd=REPO_ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    cmd_lines = [l for l in result.stdout.splitlines() if l.startswith("[CMD] ")]
    assert len(cmd_lines) == 1
