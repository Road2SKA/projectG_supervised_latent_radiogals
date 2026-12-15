"""Session-wide safety net (outputs/logs/inductive/05_incident_grid_byol_deletion.md):
a test run on 2026-12-15 (job 5640028) deleted outputs/inductive/grid_byol/
byol_runs/ (16 trained inductive-grid runs, ~5 GPU-h) via a test fixture's
own teardown (tests/test_inductive_jobs_dry_run.py's old inductive_sandbox
fixture did shutil.rmtree() on a REAL repo path). That fixture is now fixed
to build everything under tmp_path instead, but this fixture is the backstop
for every OTHER test, present and future: it snapshots the top two levels of
the real outputs/ and $PERSIST_DIR/outputs/ trees before the test session and
fails the whole session if anything was created, deleted, or modified.

Deliberately does NOT follow symlinks when recursing (e.g.
outputs/inductive/data_splits -> ../data_splits is itself a symlink into a
tree that loops back on itself) -- a symlink is recorded as a leaf (its own
lstat, not what it points to) and never descended into.
"""
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PERSIST_DIR = Path(os.environ.get("PERSIST_DIR", "/capstor/store/cscs/ska/sk036/p3_SUPLAT"))

_GUARDED_ROOTS = [REPO_ROOT / "outputs", PERSIST_DIR / "outputs"]


def _snapshot_top_two_levels(root):
    """{relative_path: (mtime_ns, size_or_None)} for root's immediate
    children and their immediate children (two levels deep) -- cheap (no
    recursion into real run trees), and enough to catch a whole-subtree
    create/delete, not just a renamed leaf file deep inside one."""
    snapshot = {}
    if not root.is_dir():
        return snapshot

    def _record(path):
        try:
            st = path.lstat()  # never follow symlinks
        except (FileNotFoundError, PermissionError):
            return
        is_file = path.is_file() and not path.is_symlink()
        snapshot[str(path.relative_to(root))] = (st.st_mtime_ns, st.st_size if is_file else None)

    try:
        level1 = sorted(root.iterdir())
    except PermissionError:
        return snapshot
    for p1 in level1:
        _record(p1)
        if p1.is_symlink() or not p1.is_dir():
            continue
        try:
            level2 = sorted(p1.iterdir())
        except (PermissionError, FileNotFoundError):
            continue
        for p2 in level2:
            _record(p2)
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def _guard_real_output_dirs_untouched():
    before = {root: _snapshot_top_two_levels(root) for root in _GUARDED_ROOTS}
    yield
    problems = []
    for root in _GUARDED_ROOTS:
        after = _snapshot_top_two_levels(root)
        b, a = before[root], after
        created = sorted(set(a) - set(b))
        deleted = sorted(set(b) - set(a))
        modified = sorted(k for k in (set(a) & set(b)) if a[k] != b[k])
        if created or deleted or modified:
            problems.append(
                f"{root}: created={created} deleted={deleted} modified={modified}")
    assert not problems, (
        "A test modified the REAL outputs/ or $PERSIST_DIR/outputs tree "
        "during this session (every test must confine writes to tmp_path, "
        "with job-script REPO_ROOT/PERSIST_DIR env overrides for anything "
        "that shells out -- see outputs/logs/inductive/"
        "05_incident_grid_byol_deletion.md):\n" + "\n".join(problems))
