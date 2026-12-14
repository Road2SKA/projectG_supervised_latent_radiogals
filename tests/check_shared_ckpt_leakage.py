"""
check_shared_ckpt_leakage.py — verifies the leakage hypothesis for the old
("shared", now-deleted) Linear-probe BYOL checkpoints used by
outputs/classifiers/finetuned_sw_cv5/without_generative/
lineareval_byol_sw_cv5_sw{0.0,0.1}_fold<i>/, whose config.log pointed at

    outputs/byol_runs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw<sw>_f1/
    data_seed_2/training_seed_2/byol_model_best.pt

-- a NON-cross-val checkpoint (no cross_val_<i> component), reused for all
5 "finetuned_sw_cv5" folds. Per scripts/train_byol.py's non-CV path, that
checkpoint's self-supervised pretraining pool was train_idx UNION test_idx
of a single 70/30 split of the FULL data_seed=2 catalogue (test images
always enter the BYOL pool, unlabelled) -- meaning every one of the 5 CV
folds' test sets (outputs/data_splits/2/cross_val_<i>/test_idx.npy, a
DIFFERENT KFold partition of that same catalogue) necessarily overlaps it.
This script splits each fold's test set into "seen" (dataset index in the
recreated shared train_idx -- pixels AND labels were used, via the
supervision-weighted BYOL loss) vs "unseen" (in the recreated shared
test_idx -- pixels only, no label exposure, per train_byol.py's "test
images always enter the BYOL training pool" design), then compares the
sw=0.1 vs sw=0.0 accuracy/F1 GAIN on each subset. If the gain is
concentrated on "seen" rows, that's consistent with leakage inflating the
apparent sw=0.1 benefit; if gains are similar on both subsets, the overlap
is not driving the result.

CPU only. Read-only: no training, no checkpoint loading, no code changed.
Run directly (not via sbatch) -- cheap: a few np.load calls and a
train_test_split.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set  # noqa: E402

DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")
LABEL_SET = "initial_pure"
DATA_SEED = 2
TEST_RATIO = 0.30
N_FOLDS = 5
SW_VALUES = [0.0, 0.1]
LINEAREVAL_NAME = {
    0.0: "lineareval_byol_sw_cv5_sw0.0_fold{fold}",
    0.1: "lineareval_byol_sw_cv5_sw0.1_fold{fold}",
}


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    persist_dir = Path(os.environ.get("PERSIST_DIR", PROJECT_ROOT))
    classifiers_dir = persist_dir / "outputs" / "classifiers" / "finetuned_sw_cv5" / "without_generative"
    splits_root = persist_dir / "outputs" / "data_splits" / str(DATA_SEED)
    byol_runs_dir = persist_dir / "outputs" / "byol_runs"

    # ── 1. Recreate the shared run's non-CV split exactly (train_byol.py) ──
    section("1. Recreating the shared non-CV split (train_byol.py ~lines 1098-1100)")
    print(f"sklearn version: {sklearn.__version__}")
    print("Non-CV path (scripts/train_byol.py:1094-1100) applies NO stratify and NO "
          "pre-filtering before the split -- quoting the exact lines:")
    print("    all_idx = np.arange(len(images))")
    print("    train_idx, test_idx = train_test_split(all_idx, test_size=TEST_RATIO, "
          "random_state=DATA_SEED)")
    print("(TRAIN_RATIO, TEST_RATIO = 0.70, 0.30; DATA_SEED = args.data_seed = 2 for this run.) "
          "`images` is the full images_filtered.npy array, loaded with no row filtering "
          "beforehand -- filtering to a specific label set only ever happens downstream, "
          "in train_baseline_classifier.py / filter_dataset_rows, never inside train_byol.py's "
          "own split.")
    print("Caveat: train_test_split's shuffling is deterministic for a given sklearn version, "
          "but NOT guaranteed identical across versions -- this recreation assumes the "
          "venv's sklearn has not changed its RandomState consumption since the original "
          "(now-deleted) run; if it has, the recreated train_idx/test_idx membership below "
          "would not exactly match what was actually used at the time.")

    images_path = DEFAULT_DATA_DIR / "images_filtered.npy"
    n_total = int(np.load(images_path, mmap_mode="r").shape[0])
    print(f"len(images) from {images_path.name}: {n_total}")

    all_idx = np.arange(n_total)
    shared_train_idx, shared_test_idx = train_test_split(
        all_idx, test_size=TEST_RATIO, random_state=DATA_SEED)
    shared_train_set = set(shared_train_idx.tolist())
    print(f"Recreated shared split: train_idx={len(shared_train_idx)}  "
          f"test_idx={len(shared_test_idx)}  (ratio train/test = "
          f"{len(shared_train_idx) / len(shared_test_idx):.4f}, expected ~{0.70/0.30:.4f})")

    # ── 2. Verify old test_labels.npy matches each CV fold's filtered test set ──
    section("2. Verifying old runs' test_labels.npy against each CV fold's filtered test set")
    labels_full = np.load(DEFAULT_DATA_DIR / "labels_filtered.npy")
    is_pure = is_pure_label_set(LABEL_SET)
    class_names = class_names_for(LABEL_SET)
    n_classes = len(class_names)
    assert is_pure, f"{LABEL_SET} expected to be single-label (is_pure); got is_pure={is_pure}"
    print(f"label_set={LABEL_SET!r}  is_pure={is_pure}  class_names={class_names}")

    fold_filtered_test_idx = {}   # fold -> dataset-level indices, filtered, in order
    fold_y_true = {}              # fold -> class ids, same order

    for fold in range(N_FOLDS):
        fold_dir = splits_root / f"cross_val_{fold}"
        test_idx_raw = np.load(fold_dir / "test_idx.npy")
        test_idx_filtered, y_filtered = filter_dataset_rows(
            labels_full, test_idx_raw, LABEL_SET, is_pure, assert_filtered=False)
        fold_filtered_test_idx[fold] = test_idx_filtered
        fold_y_true[fold] = y_filtered

        for sw in SW_VALUES:
            run_dir = classifiers_dir / LINEAREVAL_NAME[sw].format(fold=fold)
            old_labels = np.load(run_dir / "test_labels.npy")
            old_y = old_labels.argmax(axis=1) if old_labels.ndim == 2 else old_labels

            if len(old_y) != len(y_filtered):
                sys.exit(
                    f"STOP: fold {fold} sw={sw}: length mismatch -- old test_labels.npy has "
                    f"{len(old_y)} rows, recomputed filtered cross_val_{fold}/test_idx.npy "
                    f"({LABEL_SET}) has {len(y_filtered)}.")
            if not np.array_equal(old_y, y_filtered):
                n_diff = int(np.sum(old_y != y_filtered))
                sys.exit(
                    f"STOP: fold {fold} sw={sw}: {n_diff}/{len(y_filtered)} labels differ "
                    f"(order or content mismatch) between old test_labels.npy and the "
                    f"recomputed filtered test set.")
        print(f"  fold {fold}: OK -- old test_labels.npy (both sw) matches filtered "
              f"cross_val_{fold}/test_idx.npy exactly (n={len(y_filtered)}, same order).")

    # ── 3. Split each fold's test set into "seen" vs "unseen" ──────────────
    section("3. Splitting each fold's test set by membership in the shared split")
    fold_seen_mask = {}
    for fold in range(N_FOLDS):
        idx = fold_filtered_test_idx[fold]
        seen_mask = np.array([i in shared_train_set for i in idx], dtype=bool)
        fold_seen_mask[fold] = seen_mask
        n_seen, n_unseen = int(seen_mask.sum()), int((~seen_mask).sum())
        n = n_seen + n_unseen
        print(f"  fold {fold}: n={n}  seen (in shared train_idx)={n_seen} "
              f"({n_seen / n:.1%})  unseen (in shared test_idx)={n_unseen} ({n_unseen / n:.1%})")

    # ── 4. Accuracy / macro F1 gain (sw0.1 - sw0.0) per subset, per fold ────
    section("4. Accuracy / macro F1 on seen vs. unseen, sw0.0 vs sw0.1, and the gain")
    metrics = {sw: {"acc": {}, "f1": {}} for sw in SW_VALUES}
    for fold in range(N_FOLDS):
        y_true = fold_y_true[fold]
        seen_mask = fold_seen_mask[fold]
        for sw in SW_VALUES:
            run_dir = classifiers_dir / LINEAREVAL_NAME[sw].format(fold=fold)
            probs = np.load(run_dir / "test_probs.npy")
            preds = probs.argmax(axis=1)
            for subset_name, mask in [("seen", seen_mask), ("unseen", ~seen_mask)]:
                if mask.sum() == 0:
                    acc, f1 = float("nan"), float("nan")
                else:
                    acc = accuracy_score(y_true[mask], preds[mask])
                    f1 = f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)
                metrics[sw]["acc"][(fold, subset_name)] = acc
                metrics[sw]["f1"][(fold, subset_name)] = f1

    print(f"\n  {'fold':>4} {'subset':>7} {'sw0.0 acc':>10} {'sw0.1 acc':>10} {'Δacc':>8} "
          f"{'sw0.0 F1':>10} {'sw0.1 F1':>10} {'ΔF1':>8}")
    gains = {"acc": {"seen": [], "unseen": []}, "f1": {"seen": [], "unseen": []}}
    for fold in range(N_FOLDS):
        for subset_name in ("seen", "unseen"):
            a0 = metrics[0.0]["acc"][(fold, subset_name)]
            a1 = metrics[0.1]["acc"][(fold, subset_name)]
            f0 = metrics[0.0]["f1"][(fold, subset_name)]
            f1v = metrics[0.1]["f1"][(fold, subset_name)]
            d_acc, d_f1 = a1 - a0, f1v - f0
            gains["acc"][subset_name].append(d_acc)
            gains["f1"][subset_name].append(d_f1)
            print(f"  {fold:>4} {subset_name:>7} {a0:>10.4f} {a1:>10.4f} {d_acc:>+8.4f} "
                  f"{f0:>10.4f} {f1v:>10.4f} {d_f1:>+8.4f}")

    print("\n  Mean gain (sw0.1 - sw0.0) across folds (NaN-skipped -- a fold with 0 rows "
          "in a subset, e.g. a fold entirely 'seen' or entirely 'unseen', contributes no "
          "value to that subset's mean, not a 0):")
    for subset_name in ("seen", "unseen"):
        acc_vals = [v for v in gains["acc"][subset_name] if not np.isnan(v)]
        f1_vals = [v for v in gains["f1"][subset_name] if not np.isnan(v)]
        print(f"    {subset_name:>7}: Δacc = {np.mean(acc_vals):+.4f} (n={len(acc_vals)} folds)   "
              f"ΔF1 = {np.mean(f1_vals):+.4f} (n={len(f1_vals)} folds)")

    # ── Compact table: fold | n_seen | n_unseen | acc/F1 gain seen/unseen ──
    print(f"\n  {'fold':>4} | {'n_seen':>6} | {'n_unseen':>8} | {'acc gain seen':>13} | "
          f"{'acc gain unseen':>15} | {'F1 gain seen':>12} | {'F1 gain unseen':>14}")
    print("  " + "-" * 92)
    for fold in range(N_FOLDS):
        n_seen = int(fold_seen_mask[fold].sum())
        n_unseen = int((~fold_seen_mask[fold]).sum())

        def _fmt(subset_name, metric):
            v = gains[metric][subset_name][fold]
            return f"{v:+.4f}" if not np.isnan(v) else "n/a"

        print(f"  {fold:>4} | {n_seen:>6} | {n_unseen:>8} | "
              f"{_fmt('seen', 'acc'):>13} | {_fmt('unseen', 'acc'):>15} | "
              f"{_fmt('seen', 'f1'):>12} | {_fmt('unseen', 'f1'):>14}")

    print("\n  Per-class counts in the UNSEEN subset per fold (macro F1 is noisy for small "
          "classes there; accuracy is the more robust number):")
    print(f"    {'fold':>4}  " + "  ".join(f"{c:>15s}" for c in class_names))
    for fold in range(N_FOLDS):
        unseen_y = fold_y_true[fold][~fold_seen_mask[fold]]
        counts = np.bincount(unseen_y, minlength=n_classes)
        print(f"    {fold:>4}  " + "  ".join(f"{c:>15d}" for c in counts))

    # ── 5. Grep for Sep-2026 BYOL training logs for the sw=0.1 run ─────────
    section("5. Searching for 2026-09 BYOL training logs for pd128_..._sw0.1_f1")
    found_any = False
    logs_dir = persist_dir / "outputs" / "logs"
    if logs_dir.exists():
        for p in sorted(logs_dir.iterdir()):
            if "sw0.1" not in p.name and "sw0_1" not in p.name:
                continue
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            from datetime import datetime
            dt = datetime.fromtimestamp(mtime)
            if dt.year == 2026 and dt.month == 9:
                found_any = True
                print(f"  {p}  (mtime {dt.isoformat()})")
    if not found_any:
        print(f"  No files under {logs_dir} with 'sw0.1'/'sw0_1' in the name dated 2026-09.")

    doubled_dir = byol_runs_dir / "byol_runs"
    print(f"\n  Doubled-path run root ({doubled_dir}) exists: {doubled_dir.exists()} "
          "-- the original non-CV run directory and any logs/ it held appear to be "
          "fully deleted, not just the checkpoint file.")

    clean_run_dir = byol_runs_dir / "pd128_qext_v1_wd1e-3_lrconst_sw0.1_f1" / \
        f"data_seed_{DATA_SEED}" / f"training_seed_{DATA_SEED}"
    status_path = clean_run_dir / "status.json"
    cv_summary_path = clean_run_dir / "cv_summary.json"
    print(f"\n  Current (non-doubled) run dir: {clean_run_dir}")
    if status_path.exists():
        print(f"    status.json (non-CV completion marker) content: "
              f"{json.loads(status_path.read_text())}")
    else:
        print("    status.json: absent")
    if cv_summary_path.exists():
        print(f"    cv_summary.json (--cross-val completion marker) present: "
              f"{json.loads(cv_summary_path.read_text())}")
    else:
        print("    cv_summary.json: absent")
    print("    Both markers co-existing (as found) means this directory has held output "
          "from BOTH a non-CV run (status.json) and a --cross-val run (cv_summary.json, "
          "cross_val_<i>/) at different times; status.json's own 'finished_at' timestamp "
          "(content, not file mtime -- the whole tree was touched 2026-11-30) is the most "
          "reliable date for when THIS (non-doubled-path) non-CV run finished -- note this "
          "is a DIFFERENT directory from the doubled 'byol_runs/byol_runs/' one the Sep-14 "
          "linear-eval config.logs actually reference, so it does not itself confirm or "
          "date that (now fully deleted) run.")


if __name__ == "__main__":
    main()
