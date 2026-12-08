"""Checks the two nested-CV seed-2 PRODUCTION (final) job scripts
(jobs/sbatch_prod_heads_nested_seed2_v1.sh, jobs/sbatch_prod_supervised_nested_seed2_v1.sh)
and the two scripts they invoke (scripts/train_head.py,
scripts/train_supervised.py) for two invariants a production run must
never violate:

1. No production run ever reads a TUNING split file (train_tuning_idx_f{f}/
   earlystop_tuning_idx_f{f}) -- those were only ever for hyperparameter
   SELECTION (the grids_nested_seed2/ tuning grids), already finished.
   Every production run must use --split-mode final (train_final_idx_f{f}/
   earlystop_final_idx_f{f}), never --split-mode tuning and never the bare
   literal "tuning" anywhere in either job script.

2. Every production run reads test_idx.npy (and its embedding-row
   counterparts, test_index.npy/test_encodings.npy/test_projections.npy)
   ONLY via --eval-test -- i.e. (a) both job scripts always pass
   --eval-test to every python invocation, and (b) train_head.py /
   train_supervised.py themselves never load anything matching those names
   except inside their own `if args.eval_test:` guarded code.

(2b) is an AST check on the TRAINING scripts, not just the job scripts --
a job script could pass --eval-test correctly while the underlying script
had some OTHER, unguarded code path that touches test data; this closes
that gap too. Mirrors tests/test_score_nested_seed2_no_test_idx.py's
load-call-site scoping technique.
"""
import ast
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADS_JOB = REPO_ROOT / "jobs" / "_archive" / "sbatch_prod_heads_nested_seed2_v1.sh"
SUPERVISED_JOB = REPO_ROOT / "jobs" / "sbatch_prod_supervised_nested_seed2_v1.sh"
TRAIN_HEAD = REPO_ROOT / "scripts" / "train_head.py"
TRAIN_SUPERVISED = REPO_ROOT / "scripts" / "train_supervised.py"

FORBIDDEN_TEST_SUBSTRINGS = ("test_idx", "test_index", "test_encodings", "test_projections")
LOAD_FUNC_NAMES = {"load", "open", "loadtxt", "genfromtxt", "fromfile"}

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


def _load_call_sites(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else None)
            if name in LOAD_FUNC_NAMES:
                yield node


def _first_eval_test_guard_line(tree):
    """Line number of the first `if args.eval_test:` (there are exactly two
    in each script; everything test-related happens at or after the
    first)."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Attribute) and test.attr == "eval_test":
                lines.append(node.lineno)
    assert lines, "no `if args.eval_test:` guard found at all"
    return min(lines)


@pytest.mark.parametrize("script", [TRAIN_HEAD, TRAIN_SUPERVISED], ids=lambda p: p.name)
def test_training_script_only_loads_test_files_after_eval_test_guard(script):
    tree = ast.parse(script.read_text())
    guard_line = _first_eval_test_guard_line(tree)

    for call in _load_call_sites(tree):
        for sub in ast.walk(call):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                offending = [bad for bad in FORBIDDEN_TEST_SUBSTRINGS if bad in sub.value]
                if offending:
                    assert call.lineno >= guard_line, (
                        f"{script.name}: load call at line {call.lineno} references "
                        f"forbidden test name(s) {offending} via {sub.value!r}, but "
                        f"sits BEFORE the first `if args.eval_test:` guard (line {guard_line})"
                    )


@pytest.mark.parametrize("script", [TRAIN_HEAD, TRAIN_SUPERVISED], ids=lambda p: p.name)
def test_training_script_eval_test_guard_exists_exactly_twice(script):
    """Sanity check on the assumption test_training_script_only_loads_test_files_
    after_eval_test_guard relies on -- if this count ever changes, that
    test's "first guard line" logic should be re-examined by hand."""
    tree = ast.parse(script.read_text())
    count = sum(
        1 for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Attribute)
        and node.test.attr == "eval_test"
    )
    assert count == 2
