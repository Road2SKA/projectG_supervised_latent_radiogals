"""Guards against the exact class of bug that failed prod_heads_nested_seed2_v1_pbn.sh
(job 5565868) and prod_knn_rf_nested_seed2_v1_pbn.sh (job 5565869):
production_nested_seed2_pbn was missing from train_head.py's/train_knn_rf.py's
--out-dir allowed_roots whitelist, so every task failed immediately with
"--out-dir must be inside one of [...]" -- a job-time failure for
something entirely knowable at edit time.

Parses every jobs/*_pbn.sh script's GRID_DIR=/PROD_DIR= assignment
(the top-level outputs/<subdir> every --out-dir this job constructs is a
descendant of) and asserts that subdir is in train_head.py's/
train_knn_rf.py's/train_supervised.py's ALLOWED_OUTPUT_SUBDIRS -- pure
static text parsing, no subprocess, no dependency on real backbone/
selection data existing on disk (unlike the full DRY_RUN smoke tests for
these same scripts), so this runs anywhere and fails fast as a test
rather than a submitted job.
"""
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_head  # noqa: E402
import train_knn_rf  # noqa: E402
import train_supervised  # noqa: E402

PBN_SCRIPTS = sorted(REPO_ROOT.joinpath("jobs").glob("*_pbn.sh"))

# GRID_DIR=/PROD_DIR= only -- NOT the similarly-named GRIDS_DIR= (plural)
# some of these scripts also assign, which is where they READ an already-
# selected grid's selection_<group>_fold<i>.json from, never an --out-dir
# target.
OUTPUT_ROOT_RE = re.compile(r'^(?:GRID_DIR|PROD_DIR)="\$\{SUPLAT_PERSIST_DIR\}/outputs/([^/"]+)')

# Only scripts that actually INVOKE one of the three guarded training
# scripts are in scope for the GRID_DIR/PROD_DIR check below -- a *_pbn.sh
# job that merely mentions train_head.py/etc. in a header comment (e.g.
# explaining why --minimal-outputs doesn't apply to it) has no
# ALLOWED_OUTPUT_SUBDIRS whitelist to violate in the first place.
CALLS_GUARDED_SCRIPT_RE = re.compile(
    r'python\s+scripts/(?:train_head|train_knn_rf|train_supervised)\.py')
GUARDED_PBN_SCRIPTS = [
    p for p in PBN_SCRIPTS if CALLS_GUARDED_SCRIPT_RE.search(p.read_text())
]


def _extract_output_roots(script_path):
    """Returns the set of top-level outputs/<subdir> names assigned to
    GRID_DIR/PROD_DIR in `script_path` -- every --out-dir this job
    constructs is built as a deeper path under one of these, so checking
    these roots' ancestry is sufficient (matches how train_head.py's own
    _path_is_under(out_dir, root) check works)."""
    roots = set()
    for line in script_path.read_text().splitlines():
        m = OUTPUT_ROOT_RE.match(line.strip())
        if m:
            roots.add(m.group(1))
    return roots


def test_found_at_least_one_pbn_job_script():
    assert PBN_SCRIPTS, f"no jobs/*_pbn.sh scripts found under {REPO_ROOT / 'jobs'}"


def test_allowed_output_subdirs_identical_across_the_three_training_scripts():
    """A real guard is only as good as its weakest copy -- if these three
    ever drift apart, a job could pass this test's check against one
    script's list while still failing against another's at runtime."""
    assert train_head.ALLOWED_OUTPUT_SUBDIRS == train_knn_rf.ALLOWED_OUTPUT_SUBDIRS
    assert train_head.ALLOWED_OUTPUT_SUBDIRS == train_supervised.ALLOWED_OUTPUT_SUBDIRS


@pytest.mark.parametrize("script_path", GUARDED_PBN_SCRIPTS, ids=lambda p: p.name)
def test_pbn_job_output_root_is_allowed(script_path):
    roots = _extract_output_roots(script_path)
    assert roots, (
        f"{script_path.name}: no GRID_DIR=/PROD_DIR= assignment of the form "
        '\'GRID_DIR="${PERSIST_DIR}/outputs/<subdir>...\' found -- update this '
        "test's OUTPUT_ROOT_RE if this job's variable naming/shape changed.")
    for root in roots:
        assert root in train_head.ALLOWED_OUTPUT_SUBDIRS, (
            f"{script_path.name} writes to outputs/{root}/, which is NOT in "
            f"ALLOWED_OUTPUT_SUBDIRS ({train_head.ALLOWED_OUTPUT_SUBDIRS}) -- every "
            "train_head.py/train_knn_rf.py call this job makes will sys.exit with "
            "'--out-dir must be inside one of [...]' the moment it actually runs.")


def test_inductive_is_an_allowed_output_subdir():
    """outputs/logs/inductive/00_audit.md's inductive-mode plan writes
    every INDUCTIVE=1 classifier job's GRID_DIR/PROD_DIR under
    outputs/inductive/{grid_classifiers,final_classifiers}/... -- without
    "inductive" in this allowlist, every one of those jobs' train_head.py/
    train_knn_rf.py/train_supervised.py calls would sys.exit immediately."""
    assert "inductive" in train_head.ALLOWED_OUTPUT_SUBDIRS
    assert "inductive" in train_knn_rf.ALLOWED_OUTPUT_SUBDIRS
    assert "inductive" in train_supervised.ALLOWED_OUTPUT_SUBDIRS


def test_every_inductive_job_grid_dir_or_prod_dir_resolves_under_inductive():
    """For every *_pbn.sh job that has an INDUCTIVE=1 branch (grep for the
    literal switch), the GRID_DIR=/PROD_DIR= assignment inside that branch
    must itself resolve under outputs/inductive/ -- catches an inductive
    branch added with the wrong root copy-pasted from the transductive one."""
    inductive_jobs = [p for p in GUARDED_PBN_SCRIPTS if 'INDUCTIVE="${INDUCTIVE:-0}"' in p.read_text()]
    assert inductive_jobs, "expected at least one *_pbn.sh job with an INDUCTIVE switch"
    for script_path in inductive_jobs:
        text = script_path.read_text()
        # the inductive branch is the one inside `if [ "${INDUCTIVE}" = "1" ]; then ... fi`
        assert re.search(r'if \[ "\$\{INDUCTIVE\}" = "1" \].*?outputs/inductive/',
                          text, re.DOTALL), (
            f"{script_path.name}: has an INDUCTIVE switch but no GRID_DIR=/PROD_DIR= "
            "assignment under outputs/inductive/ inside its INDUCTIVE=1 branch")
