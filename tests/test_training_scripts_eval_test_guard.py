"""AST checks on scripts/train_head.py / scripts/train_supervised.py: test
data (test_idx.npy and its embedding-row counterparts, test_index.npy/
test_encodings.npy/test_projections.npy) must never be loaded except
inside their own `if args.eval_test:` guarded code.

Split out (2026-12-09) from tests/test_production_nested_seed2_v1_split_and_test_access.py
(now tests/_archive/), which bundled this still-live, script-only check
together with job-script-specific tests whose subject job scripts
(sbatch_prod_heads_nested_seed2_v1.sh, sbatch_prod_supervised_nested_seed2_v1.sh)
were both archived as superseded/vestigial -- this check has nothing to do
with either job script (train_head.py/train_supervised.py are read
directly, by path, independent of which job invokes them), so it stays
live here rather than moving with them. Mirrors
tests/test_score_nested_seed2_no_test_idx.py's load-call-site scoping
technique.
"""
import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_HEAD = REPO_ROOT / "scripts" / "train_head.py"
TRAIN_SUPERVISED = REPO_ROOT / "scripts" / "train_supervised.py"

FORBIDDEN_TEST_SUBSTRINGS = ("test_idx", "test_index", "test_encodings", "test_projections")
LOAD_FUNC_NAMES = {"load", "open", "loadtxt", "genfromtxt", "fromfile"}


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
