"""
path_remap.py — map paths stored in on-disk config.json/metadata files that
reference the 5 nested-CV outputs/ backward-compat symlinks removed in
claude/handover-nested-cv.md stage 18 (2026-12-09), to their current real
locations (see outputs/README.md / claude/archive_plan.md for the reorg).

Any config.json "run_dir" (or similar) field written BEFORE that date can
still contain one of these 5 now-dangling top-level names -- the symlinks
were removed only after every then-LIVE reference was repointed, so new
code never writes them, but old recorded paths were never rewritten in
place. Call `remap_legacy_outputs_path()` on every such stored path before
using it to touch the filesystem (open/exists/torch.load/np.load/passed
as a CLI arg to another script that will do so).

Mapping (exactly what each removed symlink pointed to):
  hyperparameter_tuning_nested_seed2 -> grid_byol
  grids_nested_seed2_pbn             -> grid_classifiers/selection
  grids_nested_seed2                 -> grid_classifiers
  byol_runs_nested_v1                -> final_byol
  production_nested_seed2_pbn        -> final_classifiers
Everything after the matched component is left unchanged -- these were
straight renames/symlinks (see claude/archive_plan.md's target-layout
table), so the rest of the stored path still resolves correctly under the
new top-level name.
"""

from pathlib import Path

LEGACY_OUTPUTS_PATH_MAP = {
    "hyperparameter_tuning_nested_seed2": "grid_byol",
    "grids_nested_seed2_pbn": "grid_classifiers/selection",
    "grids_nested_seed2": "grid_classifiers",
    "byol_runs_nested_v1": "final_byol",
    "production_nested_seed2_pbn": "final_classifiers",
}


def remap_legacy_outputs_path(path):
    """Rewrite a legacy top-level `outputs/` symlink name to its current
    real target, if present as a path COMPONENT directly under an
    `outputs` directory (never a substring match elsewhere, e.g. an
    unrelated directory that happens to share part of the name).

    Returns the same type as given (str in -> str out, Path in -> Path
    out). No-op if no legacy name is found.
    """
    is_path_obj = isinstance(path, Path)
    parts = list(Path(path).parts)

    for i, part in enumerate(parts):
        if part in LEGACY_OUTPUTS_PATH_MAP and i > 0 and parts[i - 1] == "outputs":
            replacement = LEGACY_OUTPUTS_PATH_MAP[part].split("/")
            parts = parts[:i] + replacement + parts[i + 1:]
            break  # at most one legacy top-level name can appear in a single path

    result = str(Path(*parts)) if parts else str(path)
    return Path(result) if is_path_obj else result
