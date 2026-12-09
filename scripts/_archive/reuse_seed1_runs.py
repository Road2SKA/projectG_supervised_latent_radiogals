"""
reuse_seed1_runs.py — seed-1 v2 head grid bootstrap: copy the 36
outputs/grids_seed1_test/heads/*_lr1e-3_* runs straight into their
outputs/grids_seed1_v2/heads/<v2 name>/seed_1/ locations, instead of
retraining them.

Why this is safe for these 36 head configs specifically: they were all
trained at seed 1, batch_size=256, with no LR scheduler -- the only
batch/scheduler combination the OLD (pre-virtual-epoch) grid ever used.
jobs/sbatch_regression_virtual_epoch.sh's regression check reran two of
them (one linear-head, one MLP-256 config) through the new virtual-epoch
training code and got IDENTICAL test_macro_f1 to 4 decimal places, so
retraining the rest under the new code would just reproduce the same
numbers at GPU cost for no benefit.

Why this is NOT done for supervised (no supervised code path exists in this
script at all): that same regression job's third rerun -- the supervised
config -- did NOT reproduce exactly (test_macro_f1 0.6973 -> 0.6059).
EfficientNet-B0 end-to-end training is evidently more sensitive to the
exact optimiser-step/reshuffle timing than a classifier head is, even
though both use the same virtual-epoch mechanism. So every one of the 216
v2 supervised configs (jobs/sbatch_grid_supervised_seed1_v2.sh) is trained
from scratch; none are reused.

Mechanism: shutil.copytree (a recursive copy, equivalent to `cp -r`) of the
whole old run directory (config.json, val_metrics.json, history.json,
val_probs.npy, test_metrics.json, test_probs.npy) unchanged, then patches
the COPY's config.json to add the two fields the old (pre-v2) config.json
never had: batch_size (256) and scheduler ("none") -- every run under
grids_seed1_v2/, reused or freshly trained, is expected to have both.

Refuses to do anything at all if ANY of the 36 sources is missing, or ANY
of the 36 destinations already exists (no partial copying on a conflict) --
meant to run exactly once, before jobs/sbatch_grid_heads_seed1_v2.sh (whose
skip-if-test_metrics.json-exists logic is what then leaves these 36 alone).
See jobs/sbatch_reuse_seed1_runs.sh.
"""

import json
import os
import shutil
import sys
from pathlib import Path

# ── the 36 reused configs: v1 grids_seed1_test naming, lr=1e-3 only ────────
# (jobs/sbatch_grid_heads_seed1.sh's grid -- MUST stay in sync with it, and
# the v2 naming MUST stay in sync with jobs/sbatch_grid_heads_seed1_v2.sh /
# scripts/summarise_grid_seed1.py's expected_heads_names_v2().)
HEADS_HIDDEN_TAGS = ["lin", "h256", "h512-256"]
HEADS_INPUTS = ["encoder", "projection"]
HEADS_AUGS = ["off", "quart_ext_nonoise"]
HEADS_WDS = ["0", "1e-2", "1e-1"]
REUSE_LR = "1e-3"          # the only lr these 36 old runs were ever trained at
REUSE_BATCH_SIZE = 256     # what these 36 old runs actually used
REUSE_SCHEDULER = "none"   # the old grid predates --scheduler entirely


def v1_name(htag, inp, aug, wd):
    return f"{htag}_{inp}_{aug}_lr{REUSE_LR}_wd{wd}"


def v2_name(htag, inp, aug, wd):
    return f"{htag}_{inp}_{aug}_lr{REUSE_LR}_wd{wd}_bs{REUSE_BATCH_SIZE}_sch{REUSE_SCHEDULER}"


def build_mappings(old_grid_dir, new_grid_dir):
    mappings = []
    for htag in HEADS_HIDDEN_TAGS:
        for inp in HEADS_INPUTS:
            for aug in HEADS_AUGS:
                for wd in HEADS_WDS:
                    src = old_grid_dir / v1_name(htag, inp, aug, wd)
                    dst = new_grid_dir / v2_name(htag, inp, aug, wd) / "seed_1"
                    mappings.append((src, dst))
    return mappings


def main():
    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set.")

    old_grid_dir = Path(persist_dir) / "outputs" / "grids_seed1_test" / "heads"
    new_grid_dir = Path(persist_dir) / "outputs" / "grids_seed1_v2" / "heads"

    mappings = build_mappings(old_grid_dir, new_grid_dir)
    assert len(mappings) == 36, f"expected 36 mappings, built {len(mappings)}"

    # ── pre-flight: every source must exist, no destination may exist (no
    #    partial copying -- either all 36 proceed, or none do) ─────────────
    missing_src = [src for src, _ in mappings if not src.is_dir()]
    existing_dst = [dst for _, dst in mappings if dst.exists()]
    if missing_src or existing_dst:
        if missing_src:
            print("ERROR: missing source run dir(s):")
            for src in missing_src:
                print(f"  {src}")
        if existing_dst:
            print("ERROR: destination already exists (refusing to overwrite):")
            for dst in existing_dst:
                print(f"  {dst}")
        sys.exit(1)

    # ── copy + patch config.json ────────────────────────────────────────────
    for src, dst in mappings:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)  # recursive copy, equivalent to `cp -r src dst`

        config_path = dst / "config.json"
        with open(config_path) as f:
            config = json.load(f)
        config["batch_size"] = REUSE_BATCH_SIZE
        config["scheduler"] = REUSE_SCHEDULER
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        print(f"{src} -> {dst}")

    print(f"\nReused {len(mappings)} head runs into {new_grid_dir}")


if __name__ == "__main__":
    main()
