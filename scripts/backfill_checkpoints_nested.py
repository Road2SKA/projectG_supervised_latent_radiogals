"""
backfill_checkpoints_nested.py — nested-CV sibling of backfill_checkpoints_v2.py:
add model.pt checkpoints to already-trained final_classifiers
head/supervised runs, which never persisted their weights (train_head.py /
train_supervised.py only ever keep the best state_dict in memory, evaluate
once, then discard it).

For each (model, sw, fold) needed, this re-runs train_head.py /
train_supervised.py with the EXACT args recorded in that run's own
config.json (including --seed AND --byol-subdir-name -- see below), into a
throwaway temp directory under <prod-dir>/_checkpoint_backfill_tmp/. Same
determinism/verification contract as backfill_checkpoints_v2.py: only on
an exact match (test_macro_f1/test_accuracy to 1e-9, test_probs.npy to
1e-6 max abs diff) is model.pt copied into the ORIGINAL run directory; on
any mismatch this stops immediately and leaves the temp dir for
inspection.

Differences from backfill_checkpoints_v2.py (directory shape only --
_run_backfill()/_verify_and_commit()'s verification logic is identical,
copied verbatim):
  - Head dirs are resolved via the nested GROUP_TAG naming directly
    (e.g. "Linear_encoder") instead of v2's plain-model-name +
    "_input-encoder"-suffix probe -- the input is already baked into the
    group name, so there is exactly one candidate path, not two.
  - sw>0 cells need the "_labelfix" run-suffix (2026-12-07 early-stop-
    contamination fix); sw=0.0 does not.
  - Supervised lives under task="fractions" (not "wsup") with a
    capitalized "Supervised" dir name: <prod-dir>/fractions/Supervised/f1/cross_val_<fold>/.
  - --byol-subdir-name is read from each run's OWN config.json
    ("byol_subdir_name", added alongside train_head.py's --byol-subdir-name
    flag) and passed through EXPLICITLY to the re-run invocation, falling
    back to --byol-subdir only if that key is absent (pre-flag legacy
    runs). This is not optional: train_head.py's --byol-subdir-name
    defaults to "byol", so omitting it here would silently re-run against
    the WRONG embeddings subdir for every byol_preciseBN run and this
    script's own 1e-9 verification would then correctly refuse to commit
    a checkpoint -- but for the wrong reason (noise from a different
    embeddings source, not a real reproducibility failure).
  - --prod-dir/PROD_DIR is resolved inside main() (not a module-level
    constant computed from os.environ at import time) so this module is
    importable/testable without PERSIST_DIR being set.

Usage:
  python scripts/backfill_checkpoints_nested.py --fold 0
  python scripts/backfill_checkpoints_nested.py --fold 0 1 2 3 4 --force
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from suplat.utils.path_remap import remap_legacy_outputs_path

HEAD_MODELS = ["linear", "mlp256", "mlp512x256"]
GROUP_TAG_FOR = {"linear": "Linear", "mlp256": "MLP1", "mlp512x256": "MLP2"}
SW_VALS = [0.0, 0.05, 0.1, 0.5, 1.0, 10.0]


def _fmt_f(f):
    return str(int(f)) if f == int(f) else str(f)


def labelfix_suffix(sw):
    """Mirrors jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh's RUN_SUFFIX
    logic: every sw except 0.0 gets a trailing _labelfix."""
    return "_labelfix" if sw != 0.0 else ""


def resolve_head_dir(prod_dir, model, sw, fold):
    """<prod-dir>/wsup/<GROUP_TAG>_encoder/sw<sw>_f1[_labelfix]/cross_val_<fold>/
    -- exactly one candidate, no probing (unlike v2's plain-then-suffix
    try, the nested group name already encodes "encoder")."""
    group_tag = f"{GROUP_TAG_FOR[model]}_encoder"
    run_suffix = f"sw{sw}_f1{labelfix_suffix(sw)}"
    return prod_dir / "wsup" / group_tag / run_suffix / f"cross_val_{fold}"


def supervised_dir(prod_dir, fold):
    return prod_dir / "fractions" / "Supervised" / "f1" / f"cross_val_{fold}"


def _run_backfill(run_dir, script, extra_args, tmp_out_dir, persist_dir):
    """Re-run `script` with --out-dir tmp_out_dir, --eval-test --save-checkpoint
    plus extra_args. Returns True on success (subprocess exit 0), raises on
    failure (surfaces stdout/stderr first). Identical to
    backfill_checkpoints_v2.py's own _run_backfill()."""
    if tmp_out_dir.exists():
        shutil.rmtree(tmp_out_dir)
    cmd = [sys.executable, str(ROOT / "scripts" / script), *extra_args,
           "--out-dir", str(tmp_out_dir), "--eval-test", "--save-checkpoint"]
    env = dict(os.environ, PERSIST_DIR=str(persist_dir))
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:], file=sys.stderr)
        raise RuntimeError(f"{script} failed (exit {result.returncode}) for {run_dir}")
    return True


def _verify_and_commit(orig_dir, tmp_out_dir, label):
    """Identical to backfill_checkpoints_v2.py's own _verify_and_commit()."""
    orig_metrics = json.load(open(orig_dir / "test_metrics.json"))
    tmp_metrics = json.load(open(tmp_out_dir / "test_metrics.json"))

    f1_diff = abs(orig_metrics["test_macro_f1"] - tmp_metrics["test_macro_f1"])
    acc_diff = abs(orig_metrics["test_accuracy"] - tmp_metrics["test_accuracy"])
    if f1_diff > 1e-9 or acc_diff > 1e-9:
        print(f"\n!!! MISMATCH [{label}] {orig_dir}")
        print(f"    test_macro_f1: orig={orig_metrics['test_macro_f1']!r} "
              f"reproduced={tmp_metrics['test_macro_f1']!r} diff={f1_diff:.3e}")
        print(f"    test_accuracy: orig={orig_metrics['test_accuracy']!r} "
              f"reproduced={tmp_metrics['test_accuracy']!r} diff={acc_diff:.3e}")
        print(f"    Temp run left at {tmp_out_dir} for inspection.")
        sys.exit(1)

    orig_probs = np.load(orig_dir / "test_probs.npy")
    tmp_probs = np.load(tmp_out_dir / "test_probs.npy")
    max_diff = float(np.max(np.abs(orig_probs - tmp_probs)))
    if max_diff >= 1e-6:
        print(f"\n!!! MISMATCH [{label}] {orig_dir}")
        print(f"    test_probs.npy max abs diff = {max_diff:.3e} (tolerance 1e-6)")
        print(f"    Temp run left at {tmp_out_dir} for inspection.")
        sys.exit(1)

    shutil.copy2(tmp_out_dir / "model.pt", orig_dir / "model.pt")
    shutil.rmtree(tmp_out_dir)
    print(f"  OK  [{label}] f1_diff={f1_diff:.2e} acc_diff={acc_diff:.2e} "
          f"probs_max_diff={max_diff:.2e}  -> {orig_dir / 'model.pt'}")


def backfill_head(prod_dir, tmp_root, persist_dir, model, sw, fold, byol_subdir_default, force):
    orig_dir = resolve_head_dir(prod_dir, model, sw, fold)
    if not (orig_dir / "config.json").exists():
        print(f"  [skip] no run found for model={model} sw={sw} fold={fold}: {orig_dir}")
        return
    if (orig_dir / "model.pt").exists() and not force:
        print(f"  [skip] already has model.pt: {orig_dir}")
        return

    cfg = json.load(open(orig_dir / "config.json"))
    byol_subdir = cfg.get("byol_subdir_name", byol_subdir_default)
    extra_args = [
        "--run-dir", str(remap_legacy_outputs_path(cfg["run_dir"])),
        "--byol-subdir-name", byol_subdir,
        "--splits-dir", cfg["splits_dir"],
        "--label-set", cfg["label_set"],
        "--f", str(cfg["f"]),
        "--input", cfg["input"],
        "--hidden", cfg["hidden"],
        "--aug", cfg["aug"],
        "--lr", str(cfg["lr"]),
        "--wd", str(cfg["wd"]),
        "--seed", str(cfg["seed"]),
        "--batch-size", str(cfg["batch_size"]),
        "--scheduler", cfg["scheduler"],
    ]
    label = f"{model} sw={sw} fold={fold}"
    tmp_out_dir = tmp_root / "wsup" / GROUP_TAG_FOR[model] / f"sw{sw}_f1" / f"cross_val_{fold}"
    print(f"Backfilling [{label}] from {orig_dir} (byol_subdir={byol_subdir!r}) ...")
    _run_backfill(orig_dir, "train_head.py", extra_args, tmp_out_dir, persist_dir)
    _verify_and_commit(orig_dir, tmp_out_dir, label)


def backfill_supervised(prod_dir, tmp_root, persist_dir, fold, force):
    orig_dir = supervised_dir(prod_dir, fold)
    if not orig_dir.exists():
        print(f"  [skip] no supervised run found for fold={fold}: {orig_dir}")
        return
    if (orig_dir / "model.pt").exists() and not force:
        print(f"  [skip] already has model.pt: {orig_dir}")
        return

    cfg = json.load(open(orig_dir / "config.json"))
    extra_args = [
        "--splits-dir", cfg["splits_dir"],
        "--label-set", cfg["label_set"],
        "--f", str(cfg["f"]),
        "--aug", cfg["aug"],
        "--lr", str(cfg["lr"]),
        "--wd", str(cfg["wd"]),
        "--seed", str(cfg["seed"]),
        "--batch-size", str(cfg["batch_size"]),
        "--scheduler", cfg["scheduler"],
    ]
    label = f"supervised fold={fold}"
    tmp_out_dir = tmp_root / "fractions" / "Supervised" / "f1" / f"cross_val_{fold}"
    print(f"Backfilling [{label}] from {orig_dir} ...")
    _run_backfill(orig_dir, "train_supervised.py", extra_args, tmp_out_dir, persist_dir)
    _verify_and_commit(orig_dir, tmp_out_dir, label)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-dir", default="final_classifiers",
                     help="Name of the $PERSIST_DIR/outputs/ subdirectory to backfill "
                          "(default: final_classifiers).")
    ap.add_argument("--byol-subdir", default="byol_preciseBN",
                     help="Fallback --byol-subdir-name value for runs whose config.json "
                          "predates that field (default: byol_preciseBN) -- every "
                          "final_classifiers run has this field, so this should "
                          "never actually be used against that tree.")
    ap.add_argument("--fold", type=int, nargs="+", required=True, choices=range(5))
    ap.add_argument("--models", nargs="+", default=HEAD_MODELS + ["supervised"],
                     choices=HEAD_MODELS + ["supervised"])
    ap.add_argument("--sw-vals", type=float, nargs="+", default=SW_VALS)
    ap.add_argument("--force", action="store_true",
                     help="Re-backfill even if model.pt already exists.")
    args = ap.parse_args()

    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set "
                  "(export it before running -- see jobs/*.sh).")
    persist_dir = Path(persist_dir)
    prod_dir = persist_dir / "outputs" / args.prod_dir
    tmp_root = prod_dir / "_checkpoint_backfill_tmp"

    for fold in args.fold:
        print(f"\n════════ fold {fold} ════════")
        for model in args.models:
            if model == "supervised":
                backfill_supervised(prod_dir, tmp_root, persist_dir, fold, args.force)
            else:
                for sw in args.sw_vals:
                    backfill_head(prod_dir, tmp_root, persist_dir, model, sw, fold,
                                   args.byol_subdir, args.force)

    print("\nDone.")


if __name__ == "__main__":
    main()
