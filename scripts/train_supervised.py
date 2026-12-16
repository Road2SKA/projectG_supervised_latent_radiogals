"""
train_supervised.py — train ONE fully-supervised ENB0 configuration directly
on images (no precomputed BYOL embeddings). Mirrors scripts/train_head.py in
every respect EXCEPT the model and the inputs:

  train_head.py:        precomputed embeddings -> Linear/MLP head
  train_supervised.py:  raw images -> EfficientNet-B0 (ImageNet init) -> Linear(1280, n_classes),
                         the WHOLE network trained end-to-end (no freezing).

Model: reuses create_efficientnet_b0_backbone() from
suplat/models/byol_models.py:83-111 (ImageNet-pretrained weights, first conv
averaged to 1 input channel, classifier replaced by Dropout(0.2)). The
Sequential(backbone, Flatten, Linear(1280, n_classes)) wrapping below is the
exact same construction as the 'enb0' branch of build_model() in
train_baseline_classifier.py:215-221 — i.e. this is that script's Supervised
mode (--training_mode full, no --byol_checkpoint), just driven by this
project's grid-search CLI/output conventions instead.

Label set: --label-set {initial_pure, fri_vs_frii, initial_multilabel}
(default initial_pure — matches the original seed-1 behaviour exactly).
initial_pure/fri_vs_frii are single-label (CrossEntropy + argmax);
initial_multilabel is multi-label (BCEWithLogits + sigmoid + 0.5 threshold).
Shared with scripts/train_head.py via suplat.data.label_sets
(is_pure_label_set, filter_dataset_rows) and suplat.trainer.trainer
(predict_from_logits) — not duplicated; see train_head.py's module
docstring for the full rationale. (target_tensor, train_head.py's third
shared helper, isn't needed here: ImageLabelDataset's torch.from_numpy(labels)
already preserves filter_dataset_rows's int64/float32 dtype as-is, since
labels go through a Dataset/DataLoader here rather than being turned into
tensors directly.)

Two --splits-dir layouts, selected by whether --f is given — identical rule
to train_head.py: --f omitted (default) reads train_sub_idx.npy/val_idx.npy
(make_val_split.py, already filtered to initial_pure) and ASSERTS the
--label-set filter still holds; --f given reads
train_sub_idx_f{f}.npy/val_idx_f{f}.npy (make_val_split_cv.py, ALL labelled
sources for that fraction, seed-2 production folders) and ACTIVELY filters
by --label-set's row_mask. Row counts before/after filtering are printed
either way. --splits-dir/{train_sub_idx,val_idx}.npy are DATASET-level
indices (into images_filtered.npy/labels_filtered.npy directly — there is no
embedding-row reordering to undo here, unlike train_head.py, since we index
the image array itself).

Test-set files are only read when --eval-test is passed (default off, so
default behaviour is unchanged) — test_idx.npy is filtered by --label-set's
row_mask the same way as the --f training-split path (test_idx.npy is never
pre-filtered, regardless of --f). The index/label side of this is computed
early, before config.json is written, so n_test can be recorded there — but
the actual images are only loaded and the model only evaluated on them AFTER
training/early-stopping are completely finished, exactly once, on the
already-restored best-val-epoch model.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.augmentations import get_augmentation
from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set
from suplat.models.byol_models import create_efficientnet_b0_backbone
from suplat.trainer.trainer import predict_from_logits

# ── fixed configuration (not swept via CLI — see module docstring) ──────────
# "Virtual epoch": see train_head.py's identical constant/rationale. One
# virtual epoch = VIRTUAL_EPOCH_SAMPLES (the seed-1 train_sub size) training
# samples seen, continuously (reshuffling on exhaustion), independent of
# --f/--batch-size; validation runs every
# ceil(VIRTUAL_EPOCH_SAMPLES / batch_size) optimiser steps. On seed 1 at the
# default --batch-size (256), n_train == VIRTUAL_EPOCH_SAMPLES exactly, so
# this reduces to exactly the old per-real-epoch loop — old results
# reproduce exactly.
VIRTUAL_EPOCH_SAMPLES = 3770
MAX_VIRTUAL_EPOCHS = 200
PATIENCE = 20  # virtual epochs, counted in validation checks
NUM_WORKERS = 4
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
        description="Train one fully-supervised ENB0 classifier directly on images."
    )
    ap.add_argument("--splits-dir", required=True, type=Path,
                    help="Dir containing train_sub_idx.npy / val_idx.npy (see "
                         "make_val_split.py), OR (if --f is given) "
                         "train_sub_idx_f{f}.npy / val_idx_f{f}.npy in a seed-2 "
                         "data_splits/2/cross_val_<i>/ folder (see make_val_split_cv.py).")
    ap.add_argument("--label-set", default="initial_pure",
                    choices=["initial_pure", "fri_vs_frii", "initial_multilabel"],
                    help="Label set, via suplat.data.label_sets.apply_label_set(). "
                         "Default initial_pure matches the original seed-1 behaviour.")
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
    ap.add_argument("--aug", required=True, choices=["off", "quart_ext_nonoise"],
                    help="'off': train on clean images. 'quart_ext_nonoise': "
                         "get_augmentation('quart_ext_nonoise') applied on-the-fly to "
                         "TRAINING images only — val is always clean either way.")
    ap.add_argument("--lr", required=True, type=float)
    ap.add_argument("--wd", required=True, type=float)
    ap.add_argument("--seed", required=True, type=int,
                    help="Seeds: model init (torch/cuda) and the training DataLoader's "
                         "shuffle + augmentation RNG (its own torch.Generator).")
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
                    help="Dir containing images_filtered.npy and labels_filtered.npy "
                         "(default matches make_val_split.py's default).")
    ap.add_argument("--eval-test", action="store_true", default=False,
                    help="Also evaluate the restored best-val-epoch model once on "
                         "the test set (test_idx.npy, filtered by --label-set's row "
                         "mask) after training finishes, writing test_probs.npy / "
                         "test_metrics.json. Off by default: no change to existing "
                         "outputs or behaviour.")
    ap.add_argument("--save-checkpoint", action="store_true", default=False,
                    help="Save the restored best-val-epoch model's state_dict to "
                         "--out-dir/model.pt. Off by default: no change to existing "
                         "outputs. Added so an already-trained supervised model "
                         "(which did not persist weights originally) can be "
                         "backfilled with a checkpoint by re-running with the exact "
                         "args from its own config.json, without touching any "
                         "existing output file.")
    return ap.parse_args()


def _path_is_under(path, root):
    """True if `path` equals `root` or is nested under it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class ImageLabelDataset(Dataset):
    """Mirrors RadioImageDataset in train_baseline_classifier.py:67-83: adds a
    channel dim if missing, optionally applies `transform` in __getitem__.
    `transform` is only ever passed for the TRAINING set here (val uses
    transform=None, i.e. clean images).

    `labels` is taken as-is (no forced dtype cast): filter_dataset_rows()
    already returns it as int64 class ids for single-label sets or float32
    multi-hot targets for multi-label sets, matching what
    CrossEntropyLoss/BCEWithLogitsLoss respectively expect."""

    def __init__(self, images, labels, transform=None):
        if images.ndim == 3:
            images = images[:, np.newaxis, :, :]  # (N, H, W) -> (N, 1, H, W)
        self.images = torch.from_numpy(images.astype(np.float32))
        self.labels = torch.from_numpy(labels)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[idx]


def build_model(n_classes):
    """Same construction as build_model()'s 'enb0' branch in
    train_baseline_classifier.py:215-221: ImageNet-pretrained EfficientNet-B0
    backbone (1 input channel, Dropout(0.2) in place of the ImageNet
    classifier) + a freshly/randomly-initialised Linear(1280, n_classes) head.
    The whole thing is trained end-to-end — nothing is frozen."""
    backbone = create_efficientnet_b0_backbone(num_channels=1)  # dropout_rate=0.2 default
    return nn.Sequential(backbone, nn.Flatten(), nn.Linear(1280, n_classes))


def main():
    # ── force deterministic CUDA ops ─────────────────────────────────────────
    # Seed-1 reruns of this script showed run-to-run val macro F1 differing by
    # up to ~0.08 for the IDENTICAL config/seed — traced to nondeterministic
    # cuDNN convolution algorithms (cuDNN picks among several kernels for a
    # given conv shape, some of which use nondeterministic reductions). Fixing
    # the python/numpy/torch seeds alone (torch.manual_seed, below) does not
    # cover this. Must be set before any CUDA context/op — i.e. before the
    # model, any tensor, or any DataLoader (whose workers can also touch CUDA
    # on first use) is created.
    #   - CUBLAS_WORKSPACE_CONFIG must be set before CUDA initialises cuBLAS;
    #     torch.use_deterministic_algorithms(True) requires it for certain
    #     cuBLAS ops (e.g. some matmul configurations) to have a deterministic
    #     path at all.
    #   - cudnn.deterministic=True + cudnn.benchmark=False: disables cuDNN's
    #     autotuned/nondeterministic conv algorithm selection.
    #   - use_deterministic_algorithms(True), called WITHOUT warn_only=True:
    #     if any op actually used (anywhere in training) has no deterministic
    #     implementation, this raises a RuntimeError naming that specific op,
    #     instead of silently warning and continuing nondeterministically.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    args = parse_args()

    # ── guardrail: --out-dir must live under $PERSIST_DIR/outputs/grids_seed1/ ──
    # Identical check to train_head.py: PERSIST_DIR is read from the
    # environment (must be `export`ed by whatever sbatch script launches
    # this), and --out-dir must resolve to that path or a subdirectory of it.
    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set "
                  "(export it before running — see jobs/*.sh).")
    # grids_seed1_test/ is allowed alongside grids_seed1/ so --eval-test runs
    # (which, unlike the default, read test-set files) can be kept visibly
    # separate from the plain val-only grid outputs. grids_seed1_regression/
    # is for virtual-epoch-vs-old-epoch-loop regression reruns (see
    # jobs/sbatch_regression_virtual_epoch.sh). grids_seed1_v2/ is the
    # expanded lr/wd/aug/batch/scheduler grid trained at 3 seeds each (see
    # jobs/sbatch_grid_supervised_seed1_v2.sh), one level deeper than the
    # others (<config>/seed_<s>/, not just <config>/). production_seed2/ is
    # for the --f/seed-2 production runs — a fifth, separate tree again.
    # production_seed2_v2/ is the same production tree re-run with the
    # grids_seed1_v2/ selection (see jobs/sbatch_prod_heads_seed2_v2.sh /
    # jobs/sbatch_prod_supervised_seed2_v2.sh).
    allowed_roots = [(Path(persist_dir) / "outputs" / d).resolve() for d in ALLOWED_OUTPUT_SUBDIRS]
    out_dir = args.out_dir.resolve()
    if not any(_path_is_under(out_dir, root) for root in allowed_roots):
        sys.exit(f"ERROR: --out-dir must be inside one of {allowed_roots} (got: {out_dir}).")

    if out_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_dir} already exists. Pass --overwrite to replace it.")

    # ── --split-mode validation (same rule as train_head.py) ────────────────
    if args.split_mode in ("tuning", "final") and args.f is None:
        sys.exit(f"ERROR: --split-mode {args.split_mode} requires --f.")
    if args.split_mode == "tuning" and args.eval_test:
        sys.exit("ERROR: --split-mode tuning never touches test data -- "
                  "--eval-test is not allowed with it.")

    # ── seeding ───────────────────────────────────────────────────────────────
    # torch/cuda: model init — specifically the freshly-constructed
    # Linear(1280, n_classes) head (the EfficientNet-B0 backbone itself is
    # ImageNet-pretrained + a deterministic channel-averaged first conv, so it
    # carries no random init of its own) and dropout's forward-pass randomness
    # during training. A separate torch.Generator (below) seeds the training
    # DataLoader's shuffling and worker reseeding, which in turn determines
    # the quart_ext_nonoise transforms' randomness (see prior analysis in
    # extract_cv_projections.py: those transforms draw from torch's RNG, so
    # DataLoader worker reseeding is what makes them reproducible).
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # ── labels: --label-set via apply_label_set (default initial_pure, same
    #    as make_val_split.py used) ─────────────────────────────────────────
    labels_full = np.load(args.data_dir / "labels_filtered.npy")  # (N_total, 20) multi-hot

    is_pure = is_pure_label_set(args.label_set)
    class_names = class_names_for(args.label_set)
    n_classes = len(class_names)

    # ── splits-dir indices (dataset-level). Three layouts, by --split-mode —
    #    see train_head.py's identical scheme for the full rationale:
    #    legacy: plain (--f omitted) or fraction-suffixed (--f given) --
    #      monitor (early-stop) and report (written to val_metrics.json) are
    #      the SAME val_idx[_f] set.
    #    tuning: train_tuning_idx_f{f} / earlystop_tuning_idx_f{f} (monitor)
    #      / val_idx_f{f} (report) -- monitor and report are DIFFERENT sets.
    #    final: train_final_idx_f{f} / earlystop_final_idx_f{f} for BOTH
    #      monitor and report (same set). ───────────────────────────────────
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

    # assert_filtered=True (legacy, --f omitted ONLY): --splits-dir's files
    # were already filtered to this label set's rows by make_val_split.py, so
    # filter_dataset_rows asserts that rather than re-filters.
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

    # ── test set, index/label side only (--eval-test): computed here, before
    #    config.json is written, purely so n_test can be recorded in it. The
    #    images are only loaded and the model only evaluated on them further
    #    below, strictly after training/early-stopping are finished — see
    #    module docstring. test_idx.npy is NEVER pre-filtered (unlike
    #    train_sub_idx.npy/val_idx.npy when --f is omitted), so this always
    #    actively filters (assert_filtered=False), regardless of --f.
    if args.eval_test:
        test_idx_raw = np.load(args.splits_dir / "test_idx.npy")
        test_idx, y_test = filter_dataset_rows(
            labels_full, test_idx_raw, args.label_set, is_pure, assert_filtered=False)
        print(f"test:      {len(test_idx)}/{len(test_idx_raw)} rows "
              f"after '{args.label_set}' filtering")
        n_test = len(test_idx)
    else:
        n_test = None

    # ── images: images_filtered.npy / 255, indexed directly by dataset index ──
    # (unlike train_head.py's embeddings, images_filtered.npy IS in dataset-
    # index order already — no train_index.npy-style remapping needed here.)
    images_full = np.load(args.data_dir / "images_filtered.npy").astype(np.float32) / 255.0
    X_train_imgs   = images_full[train_idx]
    X_monitor_imgs = images_full[monitor_idx]
    # report is the SAME indices as monitor (legacy/final) or a DIFFERENT
    # set (tuning, val_idx) -- see --split-mode help.
    X_report_imgs = X_monitor_imgs if report_path == monitor_path else images_full[report_idx]

    # ── on-the-fly augmentation for TRAINING images only; monitor/report are
    #    always clean ──────────────────────────────────────────────────────
    train_transform = None if args.aug == "off" else get_augmentation(args.aug)
    train_ds   = ImageLabelDataset(X_train_imgs,   y_train,   transform=train_transform)
    monitor_ds = ImageLabelDataset(X_monitor_imgs, y_monitor, transform=None)
    report_ds  = monitor_ds if report_path == monitor_path else ImageLabelDataset(
        X_report_imgs, y_report, transform=None)

    # Seeded generator for the train loader: covers shuffling AND (via
    # PyTorch's worker-reseeding from this generator's base_seed) the
    # quart_ext_nonoise transform's randomness when NUM_WORKERS > 0.
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, generator=train_generator)
    # shuffle=False so probs rows below line up with y_monitor's/y_report's order.
    monitor_loader = DataLoader(monitor_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=NUM_WORKERS)
    report_loader = monitor_loader if report_path == monitor_path else DataLoader(
        report_ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS)

    steps_per_virtual_epoch = math.ceil(VIRTUAL_EPOCH_SAMPLES / args.batch_size)

    def batch_stream():
        """Infinite stream of (xb, yb) batches, continuously re-iterating
        train_loader -- i.e. reshuffling (via train_generator's advancing
        state) whenever the full training set is exhausted, once per REAL
        pass through the data, exactly as the old per-epoch
        `for xb, yb in train_loader` loop did, just not stopping at each
        pass's end."""
        while True:
            for batch in train_loader:
                yield batch

    # ── config.json — written before training starts so a crashed/timed-out
    #    run still leaves a record of what was attempted; best_virtual_epoch/
    #    total_steps are filled in and rewritten once training finishes ──────
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "enb0_supervised", "splits_dir": str(args.splits_dir),
        "data_dir": str(args.data_dir),
        "aug": args.aug, "lr": args.lr, "wd": args.wd, "seed": args.seed,
        "label_set": args.label_set, "f": args.f, "split_mode": args.split_mode,
        "class_names": class_names, "n_classes": n_classes,
        "n_train": len(train_idx), "n_monitor": len(monitor_idx),
        # n_val is the REPORTED set's size (see train_head.py's identical
        # comment) -- key name kept for downstream readers.
        "n_val": len(report_idx), "n_test": n_test,
        "batch_size": args.batch_size, "scheduler": args.scheduler,
        "steps_per_virtual_epoch": steps_per_virtual_epoch,
        "max_virtual_epochs": MAX_VIRTUAL_EPOCHS, "patience": PATIENCE,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── model / optimiser / loss ──────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5)
    # Single-label sets: unweighted CE — see train_baseline_classifier.py /
    # run_downstream_mlp_es.py precedent: neither weights the 'initial_pure'
    # CE loss by default. initial_multilabel: independent per-class sigmoid +
    # binary cross-entropy.
    criterion = nn.CrossEntropyLoss() if is_pure else nn.BCEWithLogitsLoss()

    best_val_f1 = -1.0
    best_virtual_epoch = 0
    # Clone to CPU (not a plain deepcopy left on-device) to avoid holding two
    # full ENB0 copies in GPU memory at once — same pattern as
    # train_baseline_classifier.py's own best_state bookkeeping.
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history = []
    total_steps = 0
    stream = batch_stream()

    def run_eval(loader, n):
        """One full pass over `loader`, model.eval() + no_grad. Returns
        (loss, probs) with probs rows in the loader's dataset order
        (shuffle=False for monitor_loader/report_loader)."""
        model.eval()
        loss_total = 0.0
        all_probs = []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss_total += criterion(logits, yb).item() * len(yb)
                probs, _ = predict_from_logits(logits, is_pure)
                all_probs.append(probs)
        return loss_total / n, np.concatenate(all_probs, axis=0)

    def probs_to_preds(probs):
        """argmax for single-label sets, 0.5-threshold for multi-label —
        same rule as predict_from_logits, applied to an already-concatenated
        (N, n_classes) probs array instead of a single logits tensor."""
        return probs.argmax(axis=1) if is_pure else (probs >= 0.5).astype(np.float32)

    for virtual_epoch in range(1, MAX_VIRTUAL_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_n = 0
        for _ in range(steps_per_virtual_epoch):
            xb, yb = next(stream)
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(yb)
            epoch_n += len(yb)
            total_steps += 1
        train_loss = epoch_loss / epoch_n

        val_loss, val_probs_np = run_eval(monitor_loader, len(y_monitor))
        val_preds = probs_to_preds(val_probs_np)
        val_macro_f1 = f1_score(y_monitor, val_preds, average="macro", zero_division=0)

        if scheduler is not None:
            scheduler.step(val_macro_f1)

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_virtual_epoch = virtual_epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
    #    outputs. report == monitor (legacy/final) re-evaluates the same
    #    loader; tuning evaluates the SEPARATE val_idx_f{f} set instead,
    #    never seen during training or early stopping. ────────────────────
    model.load_state_dict(best_state)
    _, val_probs_np = run_eval(report_loader, len(y_report))
    val_preds = probs_to_preds(val_probs_np)

    val_metrics = {
        "best_epoch": best_virtual_epoch,  # key name kept for summarise_grid_seed1.py's reader
        "val_macro_f1": float(f1_score(y_report, val_preds, average="macro", zero_division=0)),
        "val_f1_per_class": f1_score(
            y_report, val_preds, average=None, labels=list(range(n_classes)), zero_division=0
        ).tolist(),
        "val_accuracy": float(accuracy_score(y_report, val_preds)),
        "class_names": class_names,
    }

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=2)
    np.save(out_dir / "val_probs.npy", val_probs_np)

    print(f"Best virtual epoch {best_virtual_epoch}: val_macro_f1={val_metrics['val_macro_f1']:.4f}  "
          f"val_accuracy={val_metrics['val_accuracy']:.4f}")

    # ── optional: evaluate the restored best-val-epoch model on the test set ──
    # Everything above (training, early stopping) is already fully finished —
    # test IMAGES are only ever loaded from here on, and the model only ever
    # run on them once, on `model` as it stands right now (already
    # model.load_state_dict(best_state)'d above). test_idx/y_test themselves
    # were already computed earlier (before config.json was written) purely
    # to get n_test.
    if args.eval_test:
        X_test_imgs = images_full[test_idx]
        test_ds = ImageLabelDataset(X_test_imgs, y_test, transform=None)  # no augmentation
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=NUM_WORKERS)

        model.eval()
        all_probs = []
        with torch.no_grad():
            for xb, _ in test_loader:
                xb = xb.to(device)
                probs, _ = predict_from_logits(model(xb), is_pure)
                all_probs.append(probs)
        test_probs_np = np.concatenate(all_probs, axis=0)
        test_preds = probs_to_preds(test_probs_np)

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
        np.save(out_dir / "test_probs.npy", test_probs_np)

        print(f"Test: macro_f1={test_metrics['test_macro_f1']:.4f}  "
              f"accuracy={test_metrics['test_accuracy']:.4f}  n_test={test_metrics['n_test']}")

    # ── optional: persist the restored best-val-epoch model's weights ─────────
    # `model` is already model.load_state_dict(best_state)'d (done right
    # before the val-output block above) and was left in eval mode by
    # run_eval()/the test loop -- this just saves exactly the weights
    # those outputs were already computed from.
    if args.save_checkpoint:
        torch.save(model.state_dict(), out_dir / "model.pt")
        print(f"Saved checkpoint -> {out_dir / 'model.pt'}")

    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
