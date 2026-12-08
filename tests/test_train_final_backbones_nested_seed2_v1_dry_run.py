"""DRY_RUN smoke test for
jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1.sh
-- the v1-restricted (VICReg-ON only) sibling of
sbatch_train_final_backbones_nested_seed2.sh. Verifies every one of the 65
array tasks (5 folds x 13 (sw, f) pairs) resolves a VICReg-on config and
writes to the new outputs/byol_runs_nested_v1 tree, never the original
outputs/byol_runs_nested/.

Only ever sets DRY_RUN=1, which makes the script print the planned
train_byol.py command without running python or touching disk -- safe to
run on the login node.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "byol_hyperparameter_tuning" / "sbatch_train_final_backbones_nested_seed2_v1.sh"
SCORING_DIR = REPO_ROOT / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"
N_TASKS = 65


def _run_dry(task_id):
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = str(task_id)
    result = subprocess.run(
        ["bash", str(SCRIPT)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, (
        f"task {task_id} exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return result.stdout


@pytest.fixture(scope="module")
def all_cmd_lines():
    lines = []
    for i in range(N_TASKS):
        stdout = _run_dry(i)
        cmds = [l[len("[CMD] "):] for l in stdout.splitlines() if l.startswith("[CMD] ")]
        assert len(cmds) == 1, f"task {i}: expected exactly 1 [CMD] line, got {len(cmds)}"
        lines.append(cmds[0])
    return lines


def test_script_exists():
    assert SCRIPT.is_file()


def test_65_unique_run_name_fold_combos(all_cmd_lines):
    # run_name alone can repeat across folds that picked the same selected
    # config (expected -- same convention as the non-v1 script: distinct
    # folds live in distinct cross_val_<i>/ subdirs under that run_name).
    combos = []
    for l in all_cmd_lines:
        tokens = l.split()
        name = tokens[tokens.index("--run-name") + 1]
        fold = tokens[tokens.index("--fold") + 1]
        combos.append((name, fold))
    assert len(combos) == N_TASKS
    assert len(set(combos)) == N_TASKS, "duplicate (run-name, fold) combo across tasks"


def test_every_run_writes_to_new_v1_tree_not_the_original(all_cmd_lines):
    for cmd in all_cmd_lines:
        tokens = cmd.split()
        out_dir = tokens[tokens.index("--output-dir") + 1]
        assert out_dir == "outputs/byol_runs_nested_v1"
        assert "byol_runs_nested_v1" not in "outputs/byol_runs_nested"  # sanity: distinct strings


def test_every_resolved_config_is_vicreg_on(all_cmd_lines):
    for cmd in all_cmd_lines:
        assert "--vicreg-var-weight 2.0" in cmd
        assert "--vicreg-cov-weight 0.2" in cmd
        assert "--vicreg-gamma 0.25" in cmd


def test_every_fold_appears_13_times(all_cmd_lines):
    folds = [cmd.split()[cmd.split().index("--fold") + 1] for cmd in all_cmd_lines]
    for f in map(str, range(5)):
        assert folds.count(f) == 13


def test_sw0_never_trained_here(all_cmd_lines):
    for cmd in all_cmd_lines:
        tokens = cmd.split()
        sw = tokens[tokens.index("--supervision-weight") + 1]
        assert sw != "0" and sw != "0.0"


def test_dry_run_never_writes_under_the_original_byol_runs_nested_tree():
    # The ORIGINAL (all-32-config-selected) tree must stay byte-for-byte
    # untouched by this v1-restricted job -- snapshot-based (not a bare
    # existence check) since outputs/byol_runs_nested_v1/ is legitimately
    # being populated concurrently by the real (non-DRY_RUN) SLURM job this
    # script was written for; a plain "does this path exist" assertion
    # would be a false positive against that unrelated, real activity.
    original_tree = REPO_ROOT / "outputs" / "byol_runs_nested"
    before = _snapshot(original_tree)
    _run_dry(0)
    after = _snapshot(original_tree)
    assert before == after


def _snapshot(root):
    if not root.is_dir():
        return {}
    snap = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            p = Path(dirpath) / fname
            st = p.stat()
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap
