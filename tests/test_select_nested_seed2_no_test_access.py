"""AST check: scripts/select_nested_seed2.py must never *load*
test_metrics.json or any test_idx/test_index/test_encodings/
test_projections file. This is a model-SELECTION script over the TUNING
grids -- the held-out test fold must stay completely unseen, so this is
checked statically (source text), not just by observing what the script
happens to load at runtime.

Deliberately scoped to call sites that look like a file load (open/
json.load/np.load/...), not to every string constant in the file -- the
module docstring itself explains *why* these files are never read, which
necessarily mentions their names without that being a load. A bare
substring scan over all string constants would flag that explanation as a
violation. Mirrors tests/test_score_nested_seed2_no_test_idx.py's approach
for the sibling BYOL-sweep selection script.
"""
import ast
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "select_nested_seed2.py"

FORBIDDEN_SUBSTRINGS = ("test_metrics", "test_idx", "test_index", "test_encodings", "test_projections")
LOAD_FUNC_NAMES = {"load", "open", "loadtxt", "genfromtxt", "fromfile"}


def _load_call_sites(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else None)
            if name in LOAD_FUNC_NAMES:
                yield node


def test_script_exists():
    assert SCRIPT.is_file(), f"missing {SCRIPT}"


def test_no_load_call_references_a_test_split_filename():
    tree = ast.parse(SCRIPT.read_text())
    for call in _load_call_sites(tree):
        for sub in ast.walk(call):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                offending = [bad for bad in FORBIDDEN_SUBSTRINGS if bad in sub.value]
                assert not offending, (
                    f"load call at line {call.lineno} references forbidden "
                    f"test-split name(s) {offending} via string {sub.value!r}"
                )


def test_no_identifier_is_named_after_a_test_split_concept():
    tree = ast.parse(SCRIPT.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.arg, ast.FunctionDef)):
            ident = getattr(node, "id", None) or getattr(node, "arg", None) or getattr(node, "name", None)
            if ident:
                offending = [bad for bad in ("test_idx", "test_index", "test_metrics") if bad in ident]
                assert not offending, f"identifier {ident!r} at line {node.lineno} looks test-split-related"


def test_scan_group_fold_only_ever_opens_config_and_val_metrics():
    """Belt-and-suspenders on top of the generic substring scan above:
    scan_group_fold() -- the one function that actually touches a run
    directory's files -- must only ever build paths named config.json or
    val_metrics.json."""
    tree = ast.parse(SCRIPT.read_text())
    scan_fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "scan_group_fold"
    )
    literal_names = {
        sub.value for sub in ast.walk(scan_fn)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value.endswith(".json")
    }
    assert literal_names == {"config.json", "val_metrics.json"}
