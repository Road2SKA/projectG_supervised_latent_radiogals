"""Covers outputs/logs/cleanup/00_audit.md §5 item 10: scripts/check_notebook_rename.py
used to hardcode REPO = Path("/users/mbredber/p3_SUPLAT") at module level,
and patch_out_dir() matched a literal "/users/mbredber/p3_SUPLAT/..." string
baked into the OUT_DIR line it rewrites -- a rename/relocation of the repo
would silently stop matching (RuntimeError: could not find OUT_DIR line to
patch), not crash loudly elsewhere. Both now derive from
Path(__file__).resolve().parent.parent. These tests never touch the real
repo's outputs/ or notebooks/ -- everything happens under tmp_path.
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_notebook_rename as cnr  # noqa: E402


def _fake_notebook(out_dir_line):
    return {
        "cells": [
            {"cell_type": "code", "source": [out_dir_line]},
            {"cell_type": "markdown", "source": ["# not code, untouched"]},
        ]
    }


def test_repo_derived_from_file_location_not_hardcoded():
    assert cnr.REPO == REPO_ROOT


def test_patch_out_dir_uses_current_repo_root(tmp_path):
    nb_path = tmp_path / "scratch.ipynb"
    nb_path.write_text(json.dumps(_fake_notebook(
        f'OUT_DIR = "{cnr.REPO / "outputs/notebook_nested_pbn"}"'
    )))

    cnr.patch_out_dir(nb_path)

    nb = json.loads(nb_path.read_text())
    assert nb["cells"][0]["source"][0] == (
        f'OUT_DIR = "{cnr.REPO / "outputs/logs/notebook_rename/run"}"'
    )
    # markdown cell must be left alone
    assert nb["cells"][1]["source"] == ["# not code, untouched"]


def test_patch_out_dir_follows_repo_if_relocated(tmp_path, monkeypatch):
    """Simulates the repo living somewhere else entirely. The pre-fix
    version hardcoded /users/mbredber/p3_SUPLAT and would have raised
    RuntimeError here instead of matching."""
    fake_repo = tmp_path / "some" / "other" / "clone_of_p3_SUPLAT"
    monkeypatch.setattr(cnr, "REPO", fake_repo)

    nb_path = tmp_path / "scratch.ipynb"
    nb_path.write_text(json.dumps(_fake_notebook(
        f'OUT_DIR = "{fake_repo / "outputs/notebook_nested_pbn"}"'
    )))

    cnr.patch_out_dir(nb_path)

    nb = json.loads(nb_path.read_text())
    patched_line = nb["cells"][0]["source"][0]
    assert patched_line == f'OUT_DIR = "{fake_repo / "outputs/logs/notebook_rename/run"}"'
    assert "/users/mbredber/p3_SUPLAT" not in patched_line


def test_patch_out_dir_raises_if_no_match(tmp_path):
    nb_path = tmp_path / "scratch.ipynb"
    nb_path.write_text(json.dumps(_fake_notebook('OUT_DIR = "/something/unrelated"')))

    try:
        cnr.patch_out_dir(nb_path)
    except RuntimeError as exc:
        assert "could not find OUT_DIR line to patch" in str(exc)
    else:
        raise AssertionError("expected RuntimeError for a non-matching OUT_DIR line")
