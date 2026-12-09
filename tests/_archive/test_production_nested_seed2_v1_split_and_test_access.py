"""RETIRED (2026-12-09) -- moved to tests/_archive/ because both subject
job scripts (jobs/_archive/sbatch_prod_heads_nested_seed2_v1.sh,
jobs/_archive/sbatch_prod_supervised_nested_seed2_v1.sh) were themselves
archived as superseded/vestigial (see claude/handover-nested-cv.md). The
two TRAIN_HEAD/TRAIN_SUPERVISED AST checks this file used to also carry
(still live -- they check scripts/train_head.py / scripts/train_supervised.py
directly, independent of either job script) were split out into
tests/test_training_scripts_eval_test_guard.py, which stays in tests/ and
keeps running. Excluded from collection (tests/_archive/ is in
collect_ignore / testpaths) -- kept on disk for reference only.

Original purpose: checks the two nested-CV seed-2 PRODUCTION (final) job
scripts for two invariants a production run must never violate:

1. No production run ever reads a TUNING split file (train_tuning_idx_f{f}/
   earlystop_tuning_idx_f{f}) -- those were only ever for hyperparameter
   SELECTION (the grids_nested_seed2/ tuning grids), already finished.
   Every production run must use --split-mode final (train_final_idx_f{f}/
   earlystop_final_idx_f{f}), never --split-mode tuning and never the bare
   literal "tuning" anywhere in either job script.

2. Every production run reads test_idx.npy (and its embedding-row
   counterparts, test_index.npy/test_encodings.npy/test_projections.npy)
   ONLY via --eval-test -- i.e. both job scripts always pass --eval-test
   to every python invocation.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADS_JOB = REPO_ROOT / "jobs" / "_archive" / "sbatch_prod_heads_nested_seed2_v1.sh"
SUPERVISED_JOB = REPO_ROOT / "jobs" / "_archive" / "sbatch_prod_supervised_nested_seed2_v1.sh"

JOB_SCRIPTS = [HEADS_JOB, SUPERVISED_JOB]


@pytest.mark.parametrize("script", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_script_exists(script):
    assert script.is_file()


# Deliberately NOT a bare "tuning" substring check: both job scripts
# legitimately reference the hpsweep tree directory name
# "hyperparameter_tuning_nested_seed2" (unrelated to --split-mode), which a
# bare substring scan would misflag. These are the actual tuning-split-mode
# concepts that must never appear in a production job script.
FORBIDDEN_TUNING_PATTERNS = (
    re.compile(r"train_tuning_idx"),
    re.compile(r"earlystop_tuning_idx"),
    re.compile(r"--split-mode\s+\n?\s*tuning\b"),
)


@pytest.mark.parametrize("script", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_script_never_mentions_tuning(script):
    """No production job script may reference the tuning split-mode or its
    split files -- tuning was only ever for hyperparameter selection grids,
    already finished and read by scripts/select_nested_seed2.py, not by
    anything with --eval-test/--save-checkpoint."""
    text = script.read_text()
    for pattern in FORBIDDEN_TUNING_PATTERNS:
        assert not pattern.search(text), (
            f"{script.name} must never reference tuning-split-mode concepts "
            f"-- found a match for {pattern.pattern!r}"
        )


@pytest.mark.parametrize("script", JOB_SCRIPTS, ids=lambda p: p.name)
def test_job_script_cmd_template_always_uses_split_mode_final_eval_test_save_checkpoint(script):
    """Both scripts build exactly one CMD=(...) template per run (reused,
    unconditionally, for every cell in their loop -- no branch ever skips
    these flags), so a single textual check on that template is sufficient
    (not just necessary) to guarantee every emitted invocation has them."""
    text = script.read_text()
    assert re.search(r"--split-mode\s+\n?\s*final", text), (
        f"{script.name}'s CMD template must pass --split-mode final"
    )
    assert "--eval-test" in text
    assert "--save-checkpoint" in text


@pytest.mark.parametrize("script,fold", [(HEADS_JOB, 0), (HEADS_JOB, 1), (SUPERVISED_JOB, 0)])
def test_dry_run_emitted_commands_use_final_split_mode_and_eval_test(script, fold):
    """Faithful (not just textual) check: actually DRY_RUN one fold and
    inspect every single emitted [CMD] line."""
    # Both HEADS_JOB and SUPERVISED_JOB here are the ORIGINAL (non-pbn)
    # production scripts -- superseded by sbatch_prod_heads_nested_seed2_v1_pbn.sh
    # (already DRY_RUN-verified separately) and PROD_DIR="production_nested_seed2"
    # (archived long before this reorg). HEADS_JOB reads
    # outputs/grids_nested_seed2/heads_v1/'s selection, which the
    # 2026-12-08 outputs/ reorg archived as superseded; SUPERVISED_JOB
    # reads outputs/grids_nested_seed2/selection_Supervised_fold<i>.json,
    # which that same reorg moved one level deeper, into
    # grid_classifiers/selection/ (live, just no longer at this exact old
    # loose path). Neither script will ever be resubmitted for real --
    # skip rather than leave a permanently-failing test. See
    # claude/archive_plan.md.
    if not (Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT/outputs/grids_nested_seed2/"
                 "selection_Linear_encoder_fold0.json").is_file()):
        pytest.skip("pre-pbn grids_nested_seed2/selection_<group>_fold<i>.json archived in the "
                    "2026-12-08 outputs/ reorg -- both these non-pbn production scripts are "
                    "dead/superseded (heads_v1/ itself may still transiently exist, empty, as a "
                    "side effect of other DRY_RUN tests' unconditional mkdir -p)")
    env = dict(os.environ)
    env["DRY_RUN"] = "1"
    env["SLURM_ARRAY_TASK_ID"] = str(fold)
    result = subprocess.run(
        ["bash", str(script)], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, (
        f"{script.name} fold {fold} exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    # Resumable scripts legitimately emit zero [CMD] lines once every cell
    # for this fold has already been run for real (SKIP "test_metrics.json
    # already exists" instead) -- same lesson as
    # tests/test_train_final_backbones_nested_seed2_v1_dry_run.py's fix:
    # assert on (CMD + SKIP) together, not on CMD being non-empty.
    cmd_lines = [l[len("[CMD] "):] for l in result.stdout.splitlines() if l.startswith("[CMD] ")]
    skip_lines = [l for l in result.stdout.splitlines() if "SKIP (test_metrics.json already exists)" in l]
    assert cmd_lines or skip_lines, (
        f"{script.name} fold {fold}: no [CMD] or SKIP lines emitted at all -- nothing to check"
    )
    for cmd in cmd_lines:
        tokens = cmd.split()
        assert "--split-mode" in tokens
        assert tokens[tokens.index("--split-mode") + 1] == "final"
        assert "--eval-test" in tokens
        assert "--save-checkpoint" in tokens
        for pattern in FORBIDDEN_TUNING_PATTERNS:
            assert not pattern.search(cmd), f"forbidden tuning pattern {pattern.pattern!r} in: {cmd}"


# TRAIN_HEAD/TRAIN_SUPERVISED AST checks moved to
# tests/test_training_scripts_eval_test_guard.py (see module docstring).
