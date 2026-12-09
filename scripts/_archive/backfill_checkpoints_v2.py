"""
backfill_checkpoints_v2.py — add model.pt checkpoints to already-trained
production_seed2_v2 head/supervised runs, which never persisted their
weights (train_head.py / train_supervised.py only ever kept the best
state_dict in memory, evaluated once, then discarded it).

For each (model, sw[, fold]) needed by the noise-robustness-v2 experiment,
this re-runs train_head.py / train_supervised.py with the EXACT args
recorded in that run's own config.json (including --seed), into a
throwaway temp directory under production_seed2_v2/_checkpoint_backfill_tmp/.
Both scripts seed everything that affects the trained weights (torch head
init / numpy minibatch order; train_supervised.py additionally forces
deterministic cuDNN), so re-running with identical args deterministically
reproduces the identical trained model -- this is verified explicitly
(not assumed) before anything is kept:

  - temp run's test_metrics.json macro F1 and accuracy must equal the
    ORIGINAL run's to within 1e-9
  - temp run's test_probs.npy must equal the original's to within 1e-6
    (max abs diff)

Only on a full match is model.pt copied into the ORIGINAL run directory
(a new file; nothing else in that directory is read for writing, so
nothing existing is overwritten). On any mismatch, this script stops
immediately, prints a diagnostic, and exits non-zero without saving a
checkpoint for that run. The temp directory is deleted after a successful
copy; left in place after a failure, for post-mortem inspection.

Usage:
  python scripts/backfill_checkpoints_v2.py --fold 0
  python scripts/backfill_checkpoints_v2.py --fold 0 1 2 3 4 --force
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
PROD_DIR = ROOT / "outputs" / "production_seed2_v2"
TMP_ROOT = PROD_DIR / "_checkpoint_backfill_tmp"

HEAD_MODELS = ["linear", "mlp256", "mlp512x256"]
SW_VALS = [0.0, 0.05, 0.1, 0.5, 1.0, 10.0]

PERSIST_DIR = os.environ.get("PERSIST_DIR")
if not PERSIST_DIR:
    sys.exit("ERROR: PERSIST_DIR environment variable is not set "
             "(export it before running -- see jobs/*.sh).")


def _fmt_f(f):
    return str(int(f)) if f == int(f) else str(f)


def _resolve_head_dir(model, sw, fold):
    """Same resolution rule as notebooks/classification_v2.ipynb's
    _v2_resolve_model_dir: try the plain 'sw<sw>_f1' path first, then the
    'sw<sw>_f1_input-encoder' suffix, verified via config.json's own
    "input" field (never inferred from the directory name alone)."""
    base_dir = PROD_DIR / "wsup" / model
    suffix_base = f"sw{sw}_f1"
    for suffix in ("", "_input-encoder"):
        cand = base_dir / f"{suffix_base}{suffix}" / f"cross_val_{fold}"
        cfg_path = cand / "config.json"
        if cfg_path.exists() and json.load(open(cfg_path)).get("input") == "encoder":
            return cand
    return None


def _run_backfill(run_dir, script, extra_args, tmp_out_dir):
    """Re-run `script` with --out-dir tmp_out_dir, --eval-test --save-checkpoint
    plus extra_args. Returns True on success (subprocess exit 0), raises on
    failure (surfaces stdout/stderr first)."""
    if tmp_out_dir.exists():
        shutil.rmtree(tmp_out_dir)
    cmd = [sys.executable, str(ROOT / "scripts" / script), *extra_args,
           "--out-dir", str(tmp_out_dir), "--eval-test", "--save-checkpoint"]
    env = dict(os.environ, PERSIST_DIR=PERSIST_DIR)
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:], file=sys.stderr)
        raise RuntimeError(f"{script} failed (exit {result.returncode}) for {run_dir}")
    return True


def _verify_and_commit(orig_dir, tmp_out_dir, label):
    """Compare tmp_out_dir's freshly-reproduced test_metrics.json/test_probs.npy
    against orig_dir's (untouched) stored ones. On match: copy model.pt into
    orig_dir and delete tmp_out_dir. On mismatch: stop and report, leave
    tmp_out_dir in place, do not touch orig_dir."""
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


def backfill_head(model, sw, fold, force):
    orig_dir = _resolve_head_dir(model, sw, fold)
    if orig_dir is None:
        print(f"  [skip] no encoder-input run found for model={model} sw={sw} fold={fold}")
        return
    if (orig_dir / "model.pt").exists() and not force:
        print(f"  [skip] already has model.pt: {orig_dir}")
        return

    cfg = json.load(open(orig_dir / "config.json"))
    extra_args = [
        "--run-dir", cfg["run_dir"],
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
    tmp_out_dir = TMP_ROOT / "wsup" / model / f"sw{sw}_f1" / f"cross_val_{fold}"
    print(f"Backfilling [{label}] from {orig_dir} ...")
    _run_backfill(orig_dir, "train_head.py", extra_args, tmp_out_dir)
    _verify_and_commit(orig_dir, tmp_out_dir, label)


def backfill_supervised(fold, force):
    orig_dir = PROD_DIR / "fractions" / "supervised" / "f1" / f"cross_val_{fold}"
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
    tmp_out_dir = TMP_ROOT / "fractions" / "supervised" / "f1" / f"cross_val_{fold}"
    print(f"Backfilling [{label}] from {orig_dir} ...")
    _run_backfill(orig_dir, "train_supervised.py", extra_args, tmp_out_dir)
    _verify_and_commit(orig_dir, tmp_out_dir, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, nargs="+", required=True, choices=range(5))
    ap.add_argument("--models", nargs="+", default=HEAD_MODELS + ["supervised"],
                     choices=HEAD_MODELS + ["supervised"])
    ap.add_argument("--sw-vals", type=float, nargs="+", default=SW_VALS)
    ap.add_argument("--force", action="store_true",
                     help="Re-backfill even if model.pt already exists.")
    args = ap.parse_args()

    for fold in args.fold:
        print(f"\n════════ fold {fold} ════════")
        for model in args.models:
            if model == "supervised":
                backfill_supervised(fold, args.force)
            else:
                for sw in args.sw_vals:
                    backfill_head(model, sw, fold, args.force)

    print("\nDone.")


if __name__ == "__main__":
    main()
