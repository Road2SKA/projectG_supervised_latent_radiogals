"""
train_head.py — train ONE classifier head configuration on precomputed BYOL
embeddings (encoder or projection), for a single point in a hyperparameter
grid (architecture x input x augmentation x lr x wd x seed). Meant to be
invoked many times, once per grid cell, each with its own --out-dir (e.g.
from a grid-search sbatch array) — this script itself does no sweeping.

Label set: --label-set {initial_pure, fri_vs_frii, initial_multilabel}
(default initial_pure — matches the original seed-1 grid exactly, so
default behaviour is unchanged). initial_pure/fri_vs_frii are single-label
(CrossEntropy + argmax); initial_multilabel is multi-label (BCEWithLogits +
sigmoid + 0.5 threshold) — see suplat.data.label_sets.apply_label_set() for
how each is derived from the raw 20-column label matrix, and
suplat.data.label_sets.is_pure_label_set() for which bucket a given
--label-set falls into. Shared with scripts/train_supervised.py via
suplat.data.label_sets (is_pure_label_set, filter_dataset_rows) and
suplat.trainer.trainer (predict_from_logits, target_tensor) — not duplicated.

Two --splits-dir layouts, selected by whether --f is given:
  --f omitted (default): --splits-dir/{train_sub_idx,val_idx}.npy, as
    written by make_val_split.py — these are ALREADY filtered to
    initial_pure rows only (make_val_split.py's own hardcoded label set), so
    this script just asserts that filter still holds for --label-set rather
    than re-filtering (silently dropping rows here would desync the
    dataset-index <-> embedding-row pairing done below).
  --f given (production/seed-2 mode): --splits-dir is a seed-2
    data_splits/2/cross_val_<i>/ folder, and {train_sub_idx,val_idx}_f{f}.npy
    (as written by make_val_split_cv.py) are read instead. These contain
    ALL labelled sources for that fraction — NOT pre-filtered to any label
    set — so here rows are actively filtered by --label-set's own row_mask.
    Row counts before/after filtering are printed either way.

Index bookkeeping (read carefully before changing this script):
  --splits-dir's train/val/test index files hold DATASET-level indices (into
  the whole images_filtered.npy/labels_filtered.npy array — see
  make_val_split.py / make_val_split_cv.py). The embedding arrays under
  --run-dir/data/byol/ (labelled_train_{projections,encodings}.npy and the
  *_aug-<name>.npy views) are stored in a DIFFERENT order: the order lab_idx
  was computed in during BYOL training/extraction. The only safe way to go
  from a dataset index to its embedding row is via data/byol/train_index.npy
  (written by extract_cv_projections.py), which lists, in order, which
  dataset index each embedding row corresponds to. This script never assumes
  positional alignment between --splits-dir indices and embedding rows.

Test-set files (test_index.npy, test_{projections,encodings}.npy) are only
read when --eval-test is passed (default off, so default behaviour is
unchanged). test_idx.npy is filtered by --label-set's row_mask the same way
as the --f training-split path above (test_idx.npy is never pre-filtered,
regardless of --f). The INDEX/LABEL side of this (which dataset indices
survive filtering, and their targets) is computed early, before config.json
is written, so n_test can be recorded there — but the actual embeddings are
only loaded and the model only evaluated on them AFTER
training/early-stopping/scaler-fitting are completely finished, exactly
once, on the already-restored best-val-epoch model. Test data never
influences training, model selection, or the scaler.
"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set
from suplat.trainer.trainer import predict_from_logits, target_tensor

# ── fixed configuration (not swept via CLI — see module docstring) ──────────
# "Virtual epoch": training iterates continuously over shuffled minibatches,
# reshuffling whenever the training set is exhausted, rather than stopping at
# the end of each real pass. One virtual epoch = VIRTUAL_EPOCH_SAMPLES (the
# seed-1 train_sub size) training samples seen, independent of --f/--batch-size,
# approximated as ceil(VIRTUAL_EPOCH_SAMPLES / batch_size) optimiser steps
# between validation checks. On seed 1 at the default --batch-size (256),
# n_train == VIRTUAL_EPOCH_SAMPLES exactly, so this reduces to exactly the old
# per-real-epoch loop (same step count, same reshuffle boundary) — old results
# reproduce exactly.
VIRTUAL_EPOCH_SAMPLES = 3770
MAX_VIRTUAL_EPOCHS = 200
PATIENCE = 20  # virtual epochs, counted in validation checks
DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")
F_CHOICES = [0.05, 0.1, 0.25, 0.5, 1]  # matches make_val_split_cv.py's F_CHOICES

# --out-dir must resolve under one of these $PERSIST_DIR/outputs/ subdirs --
# module-level (not just a local in main()) so tests/jobs can check a new
# job's target against the SAME list this script actually enforces,
# instead of a second hardcoded copy that can silently drift out of sync.
# See tests/test_pbn_job_out_dirs_allowed.py.
ALLOWED_OUTPUT_SUBDIRS = [
    "grids_seed1", "grids_seed1_test", "grids_seed1_regression", "grids_seed1_v2",
    "production_seed2", "production_seed2_v2",
    "production_nested_seed2", "final_classifiers", "grid_classifiers",
    "inductive", "seed_noise",
]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train one classifier head on precomputed BYOL embeddings."
    )
    ap.add_argument("--run-dir", required=True, type=Path,
                    help="training_seed_N dir containing data/byol/ "
                         "(labelled_train_{projections,encodings}[.npy|_aug-*.npy], "
                         "train_index.npy).")
    ap.add_argument("--byol-subdir-name", default="byol",
                    help="Name of the data/ subdir embeddings are read from "
                         "(default: byol). Use byol_preciseBN to read "
                         "precise-BN-recalibrated embeddings instead.")
    ap.add_argument("--splits-dir", required=True, type=Path,
                    help="Dir containing train_sub_idx.npy / val_idx.npy (see "
                         "make_val_split.py), OR (if --f is given) "
                         "train_sub_idx_f{f}.npy / val_idx_f{f}.npy in a seed-2 "
                         "data_splits/2/cross_val_<i>/ folder (see make_val_split_cv.py).")
    ap.add_argument("--label-set", default="initial_pure",
                    choices=["initial_pure", "fri_vs_frii", "initial_multilabel"],
                    help="Label set, via suplat.data.label_sets.apply_label_set(). "
                         "Default initial_pure matches the original seed-1 grid.")
    ap.add_argument("--f", type=float, default=None, choices=F_CHOICES,
                    help="Label fraction. If given, reads train_sub_idx_f{f}.npy / "
                         "val_idx_f{f}.npy from --splits-dir (a seed-2 cross_val_<i> "
                         "folder) instead of train_sub_idx.npy / val_idx.npy. Default "
                         "None: original seed-1 behaviour, unchanged. Required "
                         "(non-None) for --split-mode tuning/final.")
    ap.add_argument("--split-mode", choices=["legacy", "tuning", "final"], default="legacy",
                    help="legacy (default): unchanged behaviour described above -- "
                         "train on train_sub_idx[_f], early-stop AND report the "
                         "selection macro F1 on the same val_idx[_f] set. "
                         "tuning: train on train_tuning_idx_f{f}, early-stop on "
                         "earlystop_tuning_idx_f{f} (a DIFFERENT set from what's "
                         "reported), then report the selection macro F1 on "
                         "val_idx_f{f} once, after restoring the early-stop-best "
                         "weights -- --eval-test is refused in this mode (see "
                         "below). final: train on train_final_idx_f{f}, early-stop "
                         "AND report on earlystop_final_idx_f{f} (same set, same "
                         "role as legacy's val_idx -- there is no separate "
                         "selection split left once a config is already chosen); "
                         "--eval-test is the only way to additionally see test.")
    ap.add_argument("--input", required=True, choices=["encoder", "projection"],
                    help="'encoder' -> labelled_train_encodings.npy (1280-d); "
                         "'projection' -> labelled_train_projections.npy (128-d).")
    ap.add_argument("--hidden", required=True, type=str,
                    help="Comma-separated hidden layer sizes, e.g. '' for a linear "
                         "probe (no hidden layer), '256' for one hidden layer, "
                         "'512,256' for two.")
    ap.add_argument("--aug", required=True, choices=["off", "quart_ext_nonoise"],
                    help="'off': train on clean embeddings only (val is always clean "
                         "regardless). 'quart_ext_nonoise': each epoch, one of the 10 "
                         "precomputed augmented views (labelled_train_*_aug-quart_ext_nonoise.npy) "
                         "is drawn per training image.")
    ap.add_argument("--lr", required=True, type=float)
    ap.add_argument("--wd", required=True, type=float)
    ap.add_argument("--seed", required=True, type=int,
                    help="Seeds: head weight init (torch) and per-epoch minibatch "
                         "shuffling + augmented-view sampling (numpy).")
    ap.add_argument("--batch-size", type=int, default=256,
                    help="Minibatch size (default 256). Training iterates over "
                         "shuffled minibatches continuously; one virtual epoch is "
                         "ceil(VIRTUAL_EPOCH_SAMPLES / batch-size) optimiser steps.")
    ap.add_argument("--scheduler", choices=["none", "plateau"], default="none",
                    help="'none' (default): constant lr. 'plateau': "
                         "ReduceLROnPlateau(mode='max', factor=0.5, patience=5), "
                         "stepped on val macro F1 at every virtual-epoch validation "
                         "check.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow writing into an --out-dir that already exists.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Dir containing labels_filtered.npy (default matches "
                         "make_val_split.py's default).")
    ap.add_argument("--eval-test", action="store_true", default=False,
                    help="Also evaluate the restored best-val-epoch model once on "
                         "the test set (test_idx.npy, filtered by --label-set's row "
                         "mask) after training finishes, writing test_probs.npy / "
                         "test_metrics.json. Off by default: no change to existing "
                         "outputs or behaviour.")
    ap.add_argument("--save-checkpoint", action="store_true", default=False,
                    help="Save the restored best-val-epoch model's state_dict to "
                         "--out-dir/model.pt. Off by default: no change to existing "
                         "outputs. Added so already-trained heads (none of which "
                         "persisted weights originally) can be backfilled with a "
                         "checkpoint by re-running with the exact args from their "
                         "own config.json, without touching any existing output file.")
    ap.add_argument("--minimal-outputs", action="store_true", default=False,
                    help="Skip writing history.json (per-epoch log) and "
                         "val_probs.npy/test_probs.npy (predictions) -- only "
                         "config.json and val_metrics.json/test_metrics.json are "
                         "written. For grid/tuning runs, which are never reused "
                         "after selection (only the WINNING config gets retrained "
                         "for production), so the per-epoch history and raw "
                         "predictions of the ~thousands of losing configs are pure "
                         "file-count overhead. Off by default: no change to "
                         "existing behaviour.")
    return ap.parse_args()


def _path_is_under(path, root):
    """True if `path` equals `root` or is nested under it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def build_head(in_dim, hidden_sizes, n_classes):
    """Linear layers with ReLU between; no activation after the final layer
    (raw logits, fed to CrossEntropyLoss which applies log_softmax itself)."""
    layers = []
    prev = in_dim
    for h in hidden_sizes:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_classes))
    return nn.Sequential(*layers)


def main():
    args = parse_args()

    # ── guardrail: --out-dir must live under $PERSIST_DIR/outputs/grids_seed1/ ──
    # This is a grid-search script meant to be launched many times from an
    # sbatch array; this check exists so a typo'd --out-dir can't scribble
    # results somewhere unexpected (e.g. onto someone else's run directory).
    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set "
                  "(export it before running — see jobs/*.sh).")
    # grids_seed1_test/ is allowed alongside grids_seed1/ so --eval-test runs
    # (which, unlike the default, read test-set files) can be kept visibly
    # separate from the plain val-only grid outputs. grids_seed1_regression/
    # is for virtual-epoch-vs-old-epoch-loop regression reruns (see
    # jobs/sbatch_regression_virtual_epoch.sh). grids_seed1_v2/ is the
    # expanded lr/wd/aug/batch/scheduler(/input/head) grid trained at 3
    # seeds each (see jobs/sbatch_grid_heads_seed1_v2.sh /
    # jobs/sbatch_grid_supervised_seed1_v2.sh), one level deeper than the
    # others (<config>/seed_<s>/, not just <config>/). production_seed2/ is
    # for the --f/seed-2 production runs — a fifth, separate tree again.
    # production_seed2_v2/ is the same production tree re-run with the
    # grids_seed1_v2/ selection (see jobs/sbatch_prod_heads_seed2_v2.sh /
    # jobs/sbatch_prod_supervised_seed2_v2.sh). grids_nested_seed2/ and
    # production_nested_seed2/ are the --split-mode tuning/final trees for
    # the nested-CV seed-2 scheme (tuning grid search / final chosen-config
    # runs, respectively).
    allowed_roots = [(Path(persist_dir) / "outputs" / d).resolve() for d in ALLOWED_OUTPUT_SUBDIRS]
    out_dir = args.out_dir.resolve()
    if not any(_path_is_under(out_dir, root) for root in allowed_roots):
        sys.exit(f"ERROR: --out-dir must be inside one of {allowed_roots} (got: {out_dir}).")

    if out_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_dir} already exists. Pass --overwrite to replace it.")

    # ── --split-mode validation ──────────────────────────────────────────────
    # tuning/final always read fraction-suffixed files (there is no bare
    # train_tuning_idx.npy/train_final_idx.npy) -- --f is required. tuning
    # must never touch test data during hyperparameter comparison, so
    # --eval-test is refused outright rather than left to caller discipline.
    if args.split_mode in ("tuning", "final") and args.f is None:
        sys.exit(f"ERROR: --split-mode {args.split_mode} requires --f.")
    if args.split_mode == "tuning" and args.eval_test:
        sys.exit("ERROR: --split-mode tuning never touches test data -- "
                  "--eval-test is not allowed with it.")

    # ── seeding ───────────────────────────────────────────────────────────────
    # torch: head weight init (below). numpy Generator: minibatch shuffling
    # and (if --aug is on) per-epoch augmented-view sampling, both driven off
    # the same rng so a single --seed fully determines the run.
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ── labels: --label-set via apply_label_set (default initial_pure, same
    #    as make_val_split.py used) ─────────────────────────────────────────
    labels_path = args.data_dir / "labels_filtered.npy"
    labels_full = np.load(labels_path)  # (N_total, 20) multi-hot

    is_pure = is_pure_label_set(args.label_set)
    class_names = class_names_for(args.label_set)
    n_classes = len(class_names)

    # ── splits-dir indices (dataset-level). Three layouts, by --split-mode:
    #    legacy: plain (--f omitted, make_val_split.py) or fraction-suffixed
    #      (--f given, make_val_split_cv.py, seed-2 production folders) --
    #      "monitor" (used for early stopping, every virtual epoch) and
    #      "report" (evaluated once at the end, written to val_metrics.json)
    #      are the SAME val_idx[_f] set, exactly as before --split-mode existed.
    #    tuning: train_tuning_idx_f{f} for training, earlystop_tuning_idx_f{f}
    #      for monitor, val_idx_f{f} for report -- monitor and report are
    #      DIFFERENT sets (val_idx is never seen until after early stopping
    #      is completely finished).
    #    final: train_final_idx_f{f} for training, earlystop_final_idx_f{f}
    #      for BOTH monitor and report (same set) -- same monitor==report
    #      shape as legacy, just a different split.
    #    See scripts/make_val_split_cv.py / scripts/make_earlystop_splits_cv.py
    #    for how these files are produced. ────────────────────────────────────
    if args.split_mode == "legacy":
        if args.f is None:
            train_path   = args.splits_dir / "train_sub_idx.npy"
            monitor_path = args.splits_dir / "val_idx.npy"
        else:
            f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)
            train_path   = args.splits_dir / f"train_sub_idx_f{f_str}.npy"
            monitor_path = args.splits_dir / f"val_idx_f{f_str}.npy"
        report_path = monitor_path
    else:
        f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)
        if args.split_mode == "tuning":
            train_path   = args.splits_dir / f"train_tuning_idx_f{f_str}.npy"
            monitor_path = args.splits_dir / f"earlystop_tuning_idx_f{f_str}.npy"
            report_path  = args.splits_dir / f"val_idx_f{f_str}.npy"
        else:  # final
            train_path   = args.splits_dir / f"train_final_idx_f{f_str}.npy"
            monitor_path = args.splits_dir / f"earlystop_final_idx_f{f_str}.npy"
            report_path  = monitor_path

    train_idx_raw   = np.load(train_path)
    monitor_idx_raw = np.load(monitor_path)

    # ── dataset index -> embedding row, via train_index.npy (never by position) ──
    byol_dir = args.run_dir / "data" / args.byol_subdir_name
    train_index = np.load(byol_dir / "train_index.npy")
    index_to_row = {int(idx): row for row, idx in enumerate(train_index)}

    def rows_for(dataset_idx):
        try:
            return np.array([index_to_row[int(i)] for i in dataset_idx], dtype=np.int64)
        except KeyError as e:
            raise KeyError(
                f"Dataset index {e} (from --splits-dir) has no matching row in "
                f"{byol_dir / 'train_index.npy'} — --splits-dir and --run-dir "
                "disagree about the training split.") from e

    # assert_filtered=True (legacy, --f omitted ONLY): --splits-dir's files
    # were already filtered to this label set's rows by make_val_split.py, so
    # filter_dataset_rows asserts that rather than re-filters — silently
    # dropping rows here would desync (dataset_idx <-> embedding row) pairs
    # matched up via rows_for() below.
    # assert_filtered=False (legacy --f given, tuning, final, test -- always):
    # the file contains ALL labelled sources, so rows are actively filtered
    # by row_mask.
    assert_filtered = args.split_mode == "legacy" and args.f is None
    train_idx, y_train = filter_dataset_rows(
        labels_full, train_idx_raw, args.label_set, is_pure, assert_filtered)
    monitor_idx, y_monitor = filter_dataset_rows(
        labels_full, monitor_idx_raw, args.label_set, is_pure, assert_filtered)
    print(f"train:   {len(train_idx)}/{len(train_idx_raw)} rows "
          f"after '{args.label_set}' filtering")
    print(f"monitor: {len(monitor_idx)}/{len(monitor_idx_raw)} rows "
          f"after '{args.label_set}' filtering")

    if report_path == monitor_path:
        report_idx, y_report = monitor_idx, y_monitor
    else:
        report_idx_raw = np.load(report_path)
        report_idx, y_report = filter_dataset_rows(
            labels_full, report_idx_raw, args.label_set, is_pure, assert_filtered)
        print(f"report:  {len(report_idx)}/{len(report_idx_raw)} rows "
              f"after '{args.label_set}' filtering")

    train_rows   = rows_for(train_idx)
    monitor_rows = rows_for(monitor_idx)
    report_rows  = monitor_rows if report_path == monitor_path else rows_for(report_idx)

    # ── test set, index/label side only (--eval-test): computed here, before
    #    config.json is written, purely so n_test can be recorded in it. The
    #    embeddings are only loaded and the model only evaluated on them
    #    further below, strictly after training/early-stopping/scaler-fitting
    #    are finished — see module docstring. test_idx.npy is NEVER
    #    pre-filtered (unlike train_sub_idx.npy/val_idx.npy when --f is
    #    omitted), so this always actively filters (assert_filtered=False),
    #    regardless of --f.
    if args.eval_test:
        test_idx_raw = np.load(args.splits_dir / "test_idx.npy")
        test_idx, y_test = filter_dataset_rows(
            labels_full, test_idx_raw, args.label_set, is_pure, assert_filtered=False)
        print(f"test:      {len(test_idx)}/{len(test_idx_raw)} rows "
              f"after '{args.label_set}' filtering")
        n_test = len(test_idx)
    else:
        n_test = None

    # ── load embeddings ───────────────────────────────────────────────────────
    feature_name = "encodings" if args.input == "encoder" else "projections"
    clean = np.load(byol_dir / f"labelled_train_{feature_name}.npy").astype(np.float32)

    aug_views = None  # (K, N_train_total, D), only loaded when --aug is on
    if args.aug != "off":
        aug_path = byol_dir / f"labelled_train_{feature_name}_aug-{args.aug}.npy"
        aug_views = np.load(aug_path).astype(np.float32)

    X_train_clean = clean[train_rows]    # (n_train, D) — used to fit the scaler when aug is off
    X_monitor = clean[monitor_rows]      # (n_monitor, D) — early-stop set, ALWAYS clean embedding
    # report is the SAME array as monitor (legacy/final) or a different one
    # (tuning) — see module docstring / --split-mode help.
    X_report = X_monitor if report_path == monitor_path else clean[report_rows]

    # ── StandardScaler: fit on the training embeddings actually used for
    #    training (every one of the 10 views, stacked, when --aug is on;
    #    just the clean embedding otherwise), then applied to monitor/report. ──
    scaler = StandardScaler()
    if args.aug == "off":
        scaler.fit(X_train_clean)
    else:
        d = aug_views.shape[-1]
        stacked = aug_views[:, train_rows, :].reshape(-1, d)  # (K * n_train, D)
        scaler.fit(stacked)

    X_monitor_scaled = scaler.transform(X_monitor).astype(np.float32)
    X_report_scaled = (X_monitor_scaled if report_path == monitor_path
                        else scaler.transform(X_report).astype(np.float32))
    in_dim = X_monitor_scaled.shape[1]

    if args.aug == "off":
        # Training data is fixed for the whole run: scale once up front.
        X_train_scaled = scaler.transform(X_train_clean).astype(np.float32)
        aug_scaled_views = None
    else:
        # Scale all K views once up front; the per-epoch draw below just
        # indexes into this, it never re-fits or re-transforms.
        X_train_scaled = None
        aug_scaled_views = scaler.transform(
            aug_views.reshape(-1, aug_views.shape[-1])
        ).astype(np.float32).reshape(aug_views.shape)  # (K, N_train_total, D)

    n_train = len(train_rows)
    K = None if aug_scaled_views is None else aug_scaled_views.shape[0]
    steps_per_virtual_epoch = math.ceil(VIRTUAL_EPOCH_SAMPLES / args.batch_size)

    def batch_index_stream():
        """Infinite stream of (batch_idx, view_choice) pairs, batch_idx indexing
        into the 0..n_train-1 position space. Reshuffles -- and, for --aug, redraws
        the per-image view assignment -- every time the full training set is
        exhausted, i.e. once per REAL pass through the data, in the same rng-call
        order as the original per-epoch loop (view draw, then shuffle). This is
        what keeps the --aug view-assignment rule "per real pass through the
        training set" regardless of how virtual-epoch validation checks land
        relative to real-pass boundaries."""
        while True:
            view_choice = None if args.aug == "off" else rng.integers(0, K, size=n_train)
            perm = rng.permutation(n_train)
            for start in range(0, n_train, args.batch_size):
                yield perm[start:start + args.batch_size], view_choice

    def batch_embeddings(batch_idx, view_choice):
        if args.aug == "off":
            return X_train_scaled[batch_idx]
        return aug_scaled_views[view_choice[batch_idx], train_rows[batch_idx], :]

    # ── config.json — written before training starts so a crashed/timed-out
    #    run still leaves a record of what was attempted; best_virtual_epoch/
    #    total_steps are filled in and rewritten once training finishes ──────
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_str = args.hidden.strip()
    hidden_sizes = [int(h) for h in hidden_str.split(",")] if hidden_str else []
    config = {
        "run_dir": str(args.run_dir), "byol_subdir_name": args.byol_subdir_name,
        "splits_dir": str(args.splits_dir),
        "input": args.input, "hidden": args.hidden, "hidden_sizes": hidden_sizes,
        "aug": args.aug, "lr": args.lr, "wd": args.wd, "seed": args.seed,
        "label_set": args.label_set, "f": args.f, "split_mode": args.split_mode,
        "class_names": class_names, "n_classes": n_classes,
        "n_train": n_train, "n_monitor": len(monitor_rows),
        # n_val is the REPORTED set's size (same as n_monitor except in
        # tuning mode, where report is val_idx -- a different, larger set
        # than the earlystop_tuning monitor set); kept under this key name
        # for downstream readers (e.g. summarise_grid_seed1.py) unchanged.
        "n_val": len(report_rows), "n_test": n_test, "in_dim": in_dim,
        "batch_size": args.batch_size, "scheduler": args.scheduler,
        "steps_per_virtual_epoch": steps_per_virtual_epoch,
        "max_virtual_epochs": MAX_VIRTUAL_EPOCHS, "patience": PATIENCE,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── model / optimiser / loss ──────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_head(in_dim, hidden_sizes, n_classes).to(device)  # random init,
                                                                     # seeded via torch.manual_seed above
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5)
    # Single-label sets: softmax+NLL in one, raw logits in, as usual.
    # initial_multilabel: independent per-class sigmoid + binary cross-entropy.
    criterion = nn.CrossEntropyLoss() if is_pure else nn.BCEWithLogitsLoss()

    X_monitor_t = torch.from_numpy(X_monitor_scaled).to(device)
    y_monitor_t = target_tensor(y_monitor, is_pure).to(device)
    y_train_t = target_tensor(y_train, is_pure)  # batched onto device per-minibatch below

    best_val_f1 = -1.0
    best_virtual_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []
    total_steps = 0
    stream = batch_index_stream()

    for virtual_epoch in range(1, MAX_VIRTUAL_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_n = 0
        for _ in range(steps_per_virtual_epoch):
            batch_idx, view_choice = next(stream)
            xb = torch.from_numpy(batch_embeddings(batch_idx, view_choice)).to(device)
            yb = y_train_t[batch_idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_idx)
            epoch_n += len(batch_idx)
            total_steps += 1
        train_loss = epoch_loss / epoch_n

        # ── early-stop monitoring: always clean, always the full monitor set
        #    in one pass (val_idx[_f] in legacy, earlystop_tuning/final_idx_f{f}
        #    otherwise -- see --split-mode) ────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_logits = model(X_monitor_t)
            val_loss = criterion(val_logits, y_monitor_t).item()
            val_probs_np, val_preds = predict_from_logits(val_logits, is_pure)
        val_macro_f1 = f1_score(y_monitor, val_preds, average="macro", zero_division=0)

        if scheduler is not None:
            scheduler.step(val_macro_f1)

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_virtual_epoch = virtual_epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        history.append({
            "virtual_epoch": virtual_epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_macro_f1": val_macro_f1,
            "total_steps": total_steps, "best_virtual_epoch": best_virtual_epoch,
        })

        if no_improve >= PATIENCE:
            print(f"Early stopping at virtual epoch {virtual_epoch} "
                  f"(no improvement for {PATIENCE} virtual epochs).")
            break

    # ── finalise config.json now that best_virtual_epoch/total_steps are known ──
    config["best_virtual_epoch"] = best_virtual_epoch
    config["total_steps"] = total_steps
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── restore best epoch's weights before computing/saving final report
    #    outputs. report == monitor (legacy/final) reuses the exact same
    #    tensor/labels already in scope; tuning uses the SEPARATE val_idx_f{f}
    #    set, never seen during training or early stopping. ──────────────────
    X_report_t = X_monitor_t if report_path == monitor_path else torch.from_numpy(X_report_scaled).to(device)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_report_t)
        val_probs_np, val_preds = predict_from_logits(val_logits, is_pure)

    val_metrics = {
        "best_epoch": best_virtual_epoch,  # key name kept for summarise_grid_seed1.py's reader
        "val_macro_f1": float(f1_score(y_report, val_preds, average="macro", zero_division=0)),
        "val_f1_per_class": f1_score(
            y_report, val_preds, average=None, labels=list(range(n_classes)), zero_division=0
        ).tolist(),
        "val_accuracy": float(accuracy_score(y_report, val_preds)),
        "class_names": class_names,
    }

    if not args.minimal_outputs:
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=2)
    if not args.minimal_outputs:
        np.save(out_dir / "val_probs.npy", val_probs_np)

    print(f"Best virtual epoch {best_virtual_epoch}: val_macro_f1={val_metrics['val_macro_f1']:.4f}  "
          f"val_accuracy={val_metrics['val_accuracy']:.4f}")

    # ── optional: evaluate the restored best-val-epoch model on the test set ──
    # Everything above (training, early stopping, scaler fit) is already
    # fully finished by this point — test EMBEDDINGS are only ever loaded from
    # here on, and the model only ever run on them once, on `model` as it
    # stands right now (already model.load_state_dict(best_state)'d for the
    # val eval above). test_idx/y_test themselves were already computed
    # earlier (before config.json was written) purely to get n_test.
    if args.eval_test:
        # Dataset index -> embedding row via test_index.npy — a mapping
        # SEPARATE from train_index.npy's (test_{projections,encodings}.npy
        # rows follow the test extraction's own order, not train's). Never
        # assume positional alignment, same rule as train_rows/monitor_rows/report_rows above.
        test_index = np.load(byol_dir / "test_index.npy")
        test_index_to_row = {int(idx): row for row, idx in enumerate(test_index)}
        try:
            test_rows = np.array([test_index_to_row[int(i)] for i in test_idx], dtype=np.int64)
        except KeyError as e:
            raise KeyError(
                f"Dataset index {e} (from test_idx.npy) has no matching row in "
                f"{byol_dir / 'test_index.npy'}.") from e

        test_clean = np.load(byol_dir / f"test_{feature_name}.npy").astype(np.float32)
        X_test = test_clean[test_rows]
        # Same fitted scaler as train/val — transform only, never re-fit.
        X_test_scaled = scaler.transform(X_test).astype(np.float32)
        X_test_t = torch.from_numpy(X_test_scaled).to(device)

        model.eval()
        with torch.no_grad():
            test_probs_np, test_preds = predict_from_logits(model(X_test_t), is_pure)

        test_metrics = {
            "test_macro_f1": float(f1_score(y_test, test_preds, average="macro", zero_division=0)),
            "test_f1_per_class": f1_score(
                y_test, test_preds, average=None, labels=list(range(n_classes)), zero_division=0
            ).tolist(),
            "test_accuracy": float(accuracy_score(y_test, test_preds)),
            "n_test": int(len(test_idx)),
            "class_names": class_names,
        }
        with open(out_dir / "test_metrics.json", "w") as f:
            json.dump(test_metrics, f, indent=2)
        if not args.minimal_outputs:
            np.save(out_dir / "test_probs.npy", test_probs_np)

        print(f"Test: macro_f1={test_metrics['test_macro_f1']:.4f}  "
              f"accuracy={test_metrics['test_accuracy']:.4f}  n_test={test_metrics['n_test']}")

    # ── optional: persist the restored best-val-epoch model's weights ─────────
    # `model` is already model.load_state_dict(best_state)'d and in eval mode
    # (set above, before the val/test evaluation blocks) -- this just saves
    # exactly the weights those outputs were already computed from.
    if args.save_checkpoint:
        torch.save(model.state_dict(), out_dir / "model.pt")
        print(f"Saved checkpoint -> {out_dir / 'model.pt'}")

    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
