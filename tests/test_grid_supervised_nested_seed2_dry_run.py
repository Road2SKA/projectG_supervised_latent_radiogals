"""DRY_RUN smoke test for jobs/sbatch_grid_supervised_nested_seed2.sh: the
72-config (batch x scheduler x aug x lr x wd) nested-CV seed-2 TUNING grid,
x 5 outer folds = 360 (config, fold) combinations, split across 24 SLURM
array tasks.

Only ever sets DRY_RUN=1, which makes the script print every
train_supervised.py command it would run and exit without executing python
or touching disk -- safe to run on the login node.

The script is resumable (skips a (config, fold) whose val_metrics.json
already exists, even under DRY_RUN -- that check runs before the DRY_RUN
gate, by design), so "360 unique runs" is checked as [CMD] lines + SKIP
lines together, not [CMD] lines alone -- some of the 360 may legitimately
already be done by the time this test runs.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "sbatch_grid_supervised_nested_seed2.sh"
N_ARRAY_TASKS = 24
EXPECTED_TOTAL_COMBOS = 360
SKIP_RE = re.compile(r"^\[task \d+\] (?P<name>\S+) fold=(?P<fold>\d+)  SKIP \(")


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
        timeout=60,
    )
    assert result.returncode == 0, (
        f"task {task_id} exited {result.returncode}\nstdout:\n{result.stdout}"
        f"\nstderr:\n{result.stderr}"
    )
    return result.stdout


@pytest.fixture(scope="module")
def all_output():
    """(cmd_lines, skipped_combos) across all 24 array tasks. skipped_combos
    is a set of (config_name, fold) tuples for runs the script skipped
    because val_metrics.json already exists for them."""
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


def test_script_exists():
    assert SCRIPT.is_file()


def test_gives_360_unique_combos_between_cmd_and_skip(all_output):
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


def test_covers_all_72_configs_x_5_folds(all_output):
    cmd_lines, skipped = all_output
    combos = set(skipped)
    for cmd in cmd_lines:
        tokens = cmd.split()
        out_dir = Path(tokens[tokens.index("--out-dir") + 1])
        combos.add((out_dir.parent.name, int(out_dir.name.split("_")[1])))

    config_names = {c for c, _ in combos}
    folds = {f for _, f in combos}
    assert len(combos) == EXPECTED_TOTAL_COMBOS
    assert len(config_names) == 72
    assert folds == set(range(5))
