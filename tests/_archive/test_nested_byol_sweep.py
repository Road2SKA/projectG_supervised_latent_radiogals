"""Smoke-test jobs/byol_hyperparameter_tuning/sbatch_hpsweep_nested_seed2.sh in DRY_RUN mode.

Script moved to jobs/_archive/ (2026-12-08 cleanup) -- the 32-config sweep
it trains has already run and its output (outside this script's own
_archive move) was archived too; kept ACTIVE here (not skipped) since
DRY_RUN never touches that data, only prints the plan against the live
outputs/data_splits/2/ structural files, which still exist.

Context for outside readers: this repo is running a nested cross-validation
scheme where the outer loop is 5 pre-computed "seed-2" folds (train/test
index files under outputs/data_splits/2/cross_val_{0..4}/, generated once by
train_byol.py --cross-val --data-seed 2) and the inner loop is each fold's
own validation split (val_idx_f*.npy / train_sub_idx_f*.npy, carved out of
the outer fold's labelled_train_idx by a separate script,
scripts/make_val_split_cv.py, and never touched by train_byol.py).

sbatch_hpsweep_nested_seed2.sh re-runs the same 32-config (2^5) BYOL
backbone grid as sbatch_hpsweep.sh, but at supervision-weight 0, seeded to
data-seed/training-seed 2 with --cross-val, so each of its 32 SLURM array
tasks trains one config across all 5 outer folds internally (32 configs x
5 folds = 160 fold-trainings total). One grid point
("pd128_qext_v1_wd1e-3_lrconst") is already trained as the production sw=0
backbone and is reused instead of retrained.

This test only ever sets DRY_RUN=1, which makes the script print what it
would run (or reuse) and exit without invoking python or touching the
filesystem. That makes it safe to run directly on the login node: no GPU,
no training, and in particular no writes under outputs/data_splits/ (which
holds the outer-fold splits above and must stay byte-for-byte as-is for the
inner val splits to remain valid).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "jobs" / "_archive" / "sbatch_hpsweep_nested_seed2.sh"
DATA_SPLITS_DIR = REPO_ROOT / "outputs" / "data_splits" / "2"

N_CONFIGS = 32
REUSED_RUN_NAME = "pd128_qext_v1_wd1e-3_lrconst"

PD_TAGS = ["pd128", "pd512"]
AUG_TAGS = ["qext", "qsmp"]
VIC_TAGS = ["v0", "v1"]
WD_TAGS = ["wd1e-4", "wd1e-3"]
LR_TAGS = ["lrconst", "lrstep"]


def _expected_run_name(i):
    pd_i = i // 16
    aug_i = (i % 16) // 8
    vic_i = (i % 8) // 4
    wd_i = (i % 4) // 2
    lr_i = i % 2
    return f"{PD_TAGS[pd_i]}_{AUG_TAGS[aug_i]}_{VIC_TAGS[vic_i]}_{WD_TAGS[wd_i]}_{LR_TAGS[lr_i]}"


def _snapshot(root):
    """{relpath: (size, mtime_ns)} for every file under root, recursively."""
    snap = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            p = Path(dirpath) / fname
            rel = p.relative_to(root)
            st = p.stat()
            snap[str(rel)] = (st.st_size, st.st_mtime_ns)
    return snap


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


def _parse(stdout):
    run_name = None
    cmd_line = None
    reused = False
    for line in stdout.splitlines():
        if line.startswith("Run: "):
            run_name = line.split()[1]
        elif line.startswith("[CMD] "):
            cmd_line = line[len("[CMD] "):]
        elif line.startswith("[REUSE] ") and "matches existing production" in line:
            reused = True
    return run_name, cmd_line, reused


@pytest.fixture(scope="module")
def dry_run_results():
    return {i: _parse(_run_dry(i)) for i in range(N_CONFIGS)}


def test_script_exists():
    assert SCRIPT.is_file(), f"missing {SCRIPT}"


def test_covers_32_distinct_configs(dry_run_results):
    seen = {run_name for run_name, _, _ in dry_run_results.values()}
    expected = {_expected_run_name(i) for i in range(N_CONFIGS)}
    assert seen == expected
    assert len(seen) == N_CONFIGS


def test_exactly_one_config_is_reused(dry_run_results):
    reused_ids = [i for i, (_, _, reused) in dry_run_results.items() if reused]
    assert len(reused_ids) == 1, f"expected exactly one reused config, got {reused_ids}"
    run_name, cmd_line, reused = dry_run_results[reused_ids[0]]
    assert run_name == REUSED_RUN_NAME
    assert cmd_line is None, "reused config must not also print a training command"


def test_non_reused_configs_use_sw0_data_seed2_cross_val(dry_run_results):
    for i, (run_name, cmd_line, reused) in dry_run_results.items():
        if reused:
            continue
        assert cmd_line is not None, f"task {i} ({run_name}) printed neither [CMD] nor [REUSE]"
        assert "--cross-val" in cmd_line
        assert "--data-seed 2" in cmd_line
        assert "--training-seed 2" in cmd_line
        assert "--supervision-weight 0.0" in cmd_line


def test_dry_run_does_not_touch_data_splits():
    assert DATA_SPLITS_DIR.is_dir(), f"expected {DATA_SPLITS_DIR} to already exist"
    before = _snapshot(DATA_SPLITS_DIR)
    for i in range(N_CONFIGS):
        _run_dry(i)
    after = _snapshot(DATA_SPLITS_DIR)
    assert before == after, "DRY_RUN must not create, modify, or delete anything under data_splits/2"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
