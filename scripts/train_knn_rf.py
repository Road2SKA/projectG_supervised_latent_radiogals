"""
train_knn_rf.py — train ONE KNN or RF classifier configuration on
precomputed BYOL embeddings (encoder or projection), for a single point in
the KNN/RF hyperparameter grid. Sibling of scripts/train_head.py, reusing
the exact same data-loading/splits/index-bookkeeping logic (see that
script's module docstring for the full rationale) but fitting a
scikit-learn KNeighborsClassifier/RandomForestClassifier instead of
training a torch head over epochs: a single .fit() call, no validation
loop, no early stopping, no --aug/--lr/--wd/--batch-size/--scheduler axes
(none of those apply to either classifier).

Label set: --label-set {initial_pure, fri_vs_frii, initial_multilabel}
(default initial_pure). Only the single-label (is_pure) path is
implemented -- initial_multilabel is accepted on the CLI for symmetry with
train_head.py but raises NotImplementedError, since nothing in the current
KNN/RF grid/production pipeline (always task="wsup", always initial_pure)
exercises it; a MultiOutputClassifier wrapper would be needed first.

--split-mode {legacy, tuning, final} (default legacy): legacy reads
train_sub_idx[_f].npy for training (unchanged original behaviour). tuning
reads train_tuning_idx_f{f}.npy for training instead -- the SAME training
data train_head.py's --split-mode tuning uses -- for a like-for-like
comparison with the heads grid; --f is required and --eval-test is refused
in this mode (same hard rule as train_head.py's tuning mode). final reads
train_final_idx_f{f}.npy for training (the SAME training data
train_head.py's --split-mode final uses) and reports on
earlystop_final_idx_f{f}.npy as "val" -- there is no early-stopping LOOP
either way (KNN/RF fit once), so this is a plain evaluation split, not a
monitor; --f is required and --eval-test is the normal way this mode is
used (production). legacy/tuning report on val_idx_f{f}.npy.

Writes the SAME config.json / val_metrics.json / test_metrics.json /
val_probs.npy / test_probs.npy schema as train_head.py, so
scripts/summarise_grid_seed1.py and scripts/summarise_production_seed2.py
read KNN/RF runs with no changes beyond knowing about the new model groups
-- see those scripts' own KNN/RF additions. config.json additionally
carries "aug"/"lr"/"wd"/"batch_size"/"scheduler" placeholder values (aug="off",
lr=0, wd=0, batch_size=256, scheduler="none") purely so
summarise_grid_seed1.py's build_row_v2() (which reads those keys
unconditionally, regardless of model group) doesn't KeyError; they are not
real hyperparameters here. "trainable_params" is reported as 0 for every
KNN/RF config (neither has a PyTorch-style trainable-parameter count) --
deliberately a CONSTANT within each classifier's grid, so
summarise_grid_seed1.py's "fewest trainable params" tie-break step is
always a tie among a group's own configs and falls through to the next
tie-break level, per the KNN/RF addition's own spec.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set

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
# Placeholder values for config.json keys build_row_v2() reads unconditionally
# (not real hyperparameters for KNN/RF) -- see module docstring.
PLACEHOLDER_AUG = "off"
PLACEHOLDER_LR = 0.0
PLACEHOLDER_WD = 0.0
PLACEHOLDER_BATCH = 256
PLACEHOLDER_SCHEDULER = "none"


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train one KNN or RF classifier on precomputed BYOL embeddings."
    )
    ap.add_argument("--run-dir", required=True, type=Path,
                    help="training_seed_N dir containing data/byol/ "
                         "(labelled_train_{projections,encodings}.npy, train_index.npy).")
    ap.add_argument("--byol-subdir-name", default="byol",
                    help="Name of the data/ subdir embeddings are read from "
                         "(default: byol). Use byol_preciseBN to read "
                         "precise-BN-recalibrated embeddings instead.")
    ap.add_argument("--splits-dir", required=True, type=Path,
                    help="Dir containing train_sub_idx.npy / val_idx.npy, OR (if --f is "
                         "given) train_sub_idx_f{f}.npy / val_idx_f{f}.npy in a seed-2 "
                         "data_splits/2/cross_val_<i>/ folder -- same two layouts as "
                         "scripts/train_head.py. --split-mode tuning reads "
                         "train_tuning_idx_f{f}.npy for training instead -- see "
                         "--split-mode help.")
    ap.add_argument("--split-mode", choices=["legacy", "tuning", "final"], default="legacy",
                    help="legacy (default): train on train_sub_idx[_f], report on "
                         "val_idx[_f] (unchanged original behaviour). tuning: train on "
                         "train_tuning_idx_f{f} instead -- the same training data "
                         "train_head.py's --split-mode tuning uses -- still report on "
                         "val_idx_f{f}. Requires --f; refuses --eval-test. final: train on "
                         "train_final_idx_f{f}, report on earlystop_final_idx_f{f}. "
                         "Requires --f; --eval-test is the normal way this is used "
                         "(see module docstring).")
    ap.add_argument("--label-set", default="initial_pure",
                    choices=["initial_pure", "fri_vs_frii", "initial_multilabel"],
                    help="Label set. Only the is_pure path (initial_pure/fri_vs_frii) "
                         "is implemented -- see module docstring.")
    ap.add_argument("--f", type=float, default=None, choices=F_CHOICES,
                    help="Label fraction. If given, reads the fraction-suffixed "
                         "seed-2 splits files instead of the plain seed-1 ones.")
    ap.add_argument("--input", required=True, choices=["encoder", "projection"],
                    help="'encoder' -> labelled_train_encodings.npy (1280-d); "
                         "'projection' -> labelled_train_projections.npy (128-d).")
    ap.add_argument("--classifier", required=True, choices=["knn", "rf"])
    ap.add_argument("--k", type=int, default=None,
                    help="KNN: number of neighbours (required if --classifier knn).")
    ap.add_argument("--weights", choices=["uniform", "distance"], default=None,
                    help="KNN: neighbour weighting (required if --classifier knn). "
                         "Always used with metric='cosine', algorithm='brute' "
                         "(cosine isn't supported by the tree-based algorithms).")
    ap.add_argument("--n-estimators", type=int, default=None,
                    help="RF: number of trees (required if --classifier rf).")
    ap.add_argument("--max-depth", type=str, default=None,
                    help="RF: max tree depth, an int or the literal string 'none' for "
                         "unlimited depth (required if --classifier rf).")
    ap.add_argument("--min-samples-leaf", type=int, default=None,
                    help="RF: min samples per leaf (required if --classifier rf).")
    ap.add_argument("--seed", required=True, type=int,
                    help="RF: random_state (bagging/feature subsampling). KNN is "
                         "deterministic and ignores this beyond recording it in "
                         "config.json -- the grid/production pipelines still train "
                         "and write one seed_<s>/ directory per seed for KNN so "
                         "scripts/summarise_grid_seed1.py's multi-seed mean/std "
                         "machinery works unchanged (all seeds will be identical).")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow writing into an --out-dir that already exists.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Dir containing labels_filtered.npy (default matches "
                         "make_val_split.py's default).")
    ap.add_argument("--eval-test", action="store_true", default=False,
                    help="Also evaluate on the test set (test_idx.npy, filtered by "
                         "--label-set's row mask), writing test_probs.npy / "
                         "test_metrics.json. Off by default.")
    ap.add_argument("--minimal-outputs", action="store_true", default=False,
                    help="Skip writing val_probs.npy/test_probs.npy (predictions) "
                         "-- only config.json and val_metrics.json/test_metrics.json "
                         "are written. For grid/tuning runs, never reused after "
                         "selection. Off by default: no change to existing behaviour.")
    args = ap.parse_args()

    if args.classifier == "knn":
        if args.k is None or args.weights is None:
            ap.error("--classifier knn requires --k and --weights.")
    else:
        if args.n_estimators is None or args.max_depth is None or args.min_samples_leaf is None:
            ap.error("--classifier rf requires --n-estimators, --max-depth and "
                     "--min-samples-leaf.")
    return args


def _path_is_under(path, root):
    """True if `path` equals `root` or is nested under it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _parse_max_depth(s):
    return None if s.lower() == "none" else int(s)


def build_classifier(args):
    if args.classifier == "knn":
        return KNeighborsClassifier(
            n_neighbors=args.k, weights=args.weights, metric="cosine", algorithm="brute")
    return RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=_parse_max_depth(args.max_depth),
        min_samples_leaf=args.min_samples_leaf, random_state=args.seed, n_jobs=-1)


def _expand_proba(proba, classes_seen, n_classes):
    """clf.predict_proba() only returns columns for classes actually present
    in the training fold (clf.classes_); expand to the full (N, n_classes)
    array other code can safely index with any class id in range(n_classes),
    zero-filling columns for classes unseen during training -- same
    convention as scripts/run_downstream_classifiers.py's _fit_and_eval()."""
    if proba.shape[1] == n_classes:
        return proba
    full = np.zeros((proba.shape[0], n_classes), dtype=proba.dtype)
    for j, c in enumerate(classes_seen):
        full[:, int(c)] = proba[:, j]
    return full


def main():
    args = parse_args()
    if not is_pure_label_set(args.label_set):
        raise NotImplementedError(
            f"--label-set {args.label_set!r} is multi-label; train_knn_rf.py only "
            "implements the single-label (is_pure) path -- see module docstring.")

    # ── --split-mode validation (same rules as train_head.py's tuning/final modes) ──
    if args.split_mode in ("tuning", "final") and args.f is None:
        sys.exit(f"ERROR: --split-mode {args.split_mode} requires --f.")
    if args.split_mode == "tuning" and args.eval_test:
        sys.exit("ERROR: --split-mode tuning never touches test data -- "
                  "--eval-test is not allowed with it.")

    # ── guardrail: --out-dir must live under one of the same allowed roots
    #    as scripts/train_head.py (identical check, duplicated rather than
    #    imported to keep this script runnable standalone). grids_nested_seed2/
    #    and production_nested_seed2/ are the nested-CV seed-2 trees --
    #    added for --split-mode tuning's KNN/RF-on-nested-grid appendix use. ──
    persist_dir = os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: PERSIST_DIR environment variable is not set "
                  "(export it before running — see jobs/*.sh).")
    allowed_roots = [(Path(persist_dir) / "outputs" / d).resolve() for d in ALLOWED_OUTPUT_SUBDIRS]
    out_dir = args.out_dir.resolve()
    if not any(_path_is_under(out_dir, root) for root in allowed_roots):
        sys.exit(f"ERROR: --out-dir must be inside one of {allowed_roots} (got: {out_dir}).")

    if out_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_dir} already exists. Pass --overwrite to replace it.")

    # ── labels ───────────────────────────────────────────────────────────────
    labels_full = np.load(args.data_dir / "labels_filtered.npy")
    is_pure = True  # enforced above
    class_names = class_names_for(args.label_set)
    n_classes = len(class_names)

    # ── splits-dir indices -- legacy: identical two-layout logic to
    #    train_head.py. tuning: train on train_tuning_idx_f{f} instead (the
    #    same training data train_head.py's --split-mode tuning uses), still
    #    report on val_idx_f{f}. final: train_final_idx_f{f} for training,
    #    earlystop_final_idx_f{f} for report -- no separate monitor/early-stop
    #    split either way, see module docstring. ─────────────────────────────
    if args.split_mode == "tuning":
        f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)
        train_sub_path = args.splits_dir / f"train_tuning_idx_f{f_str}.npy"
        val_path       = args.splits_dir / f"val_idx_f{f_str}.npy"
    elif args.split_mode == "final":
        f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)
        train_sub_path = args.splits_dir / f"train_final_idx_f{f_str}.npy"
        val_path       = args.splits_dir / f"earlystop_final_idx_f{f_str}.npy"
    elif args.f is None:
        train_sub_path = args.splits_dir / "train_sub_idx.npy"
        val_path       = args.splits_dir / "val_idx.npy"
    else:
        f_str = str(int(args.f)) if args.f == int(args.f) else str(args.f)
        train_sub_path = args.splits_dir / f"train_sub_idx_f{f_str}.npy"
        val_path       = args.splits_dir / f"val_idx_f{f_str}.npy"
    train_sub_idx_raw = np.load(train_sub_path)
    val_idx_raw       = np.load(val_path)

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

    assert_filtered = args.f is None
    train_sub_idx, y_train = filter_dataset_rows(
        labels_full, train_sub_idx_raw, args.label_set, is_pure, assert_filtered)
    val_idx, y_val = filter_dataset_rows(
        labels_full, val_idx_raw, args.label_set, is_pure, assert_filtered)
    print(f"train_sub: {len(train_sub_idx)}/{len(train_sub_idx_raw)} rows "
          f"after '{args.label_set}' filtering")
    print(f"val:       {len(val_idx)}/{len(val_idx_raw)} rows "
          f"after '{args.label_set}' filtering")

    train_rows = rows_for(train_sub_idx)
    val_rows   = rows_for(val_idx)

    if args.eval_test:
        test_idx_raw = np.load(args.splits_dir / "test_idx.npy")
        test_idx, y_test = filter_dataset_rows(
            labels_full, test_idx_raw, args.label_set, is_pure, assert_filtered=False)
        print(f"test:      {len(test_idx)}/{len(test_idx_raw)} rows "
              f"after '{args.label_set}' filtering")
        n_test = len(test_idx)
    else:
        n_test = None

    # ── embeddings + scaler (no --aug path here -- KNN/RF train on clean
    #    embeddings only, see module docstring) ──────────────────────────────
    feature_name = "encodings" if args.input == "encoder" else "projections"
    clean = np.load(byol_dir / f"labelled_train_{feature_name}.npy").astype(np.float32)

    X_train = clean[train_rows]
    X_val = clean[val_rows]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    in_dim = X_val_scaled.shape[1]
    n_train = len(train_rows)

    # ── config.json ───────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_dir": str(args.run_dir), "byol_subdir_name": args.byol_subdir_name,
        "splits_dir": str(args.splits_dir),
        "input": args.input, "hidden": "", "classifier": args.classifier,
        "seed": args.seed, "label_set": args.label_set, "f": args.f,
        "split_mode": args.split_mode,
        "class_names": class_names, "n_classes": n_classes,
        "n_train": n_train, "n_val": len(val_rows), "n_test": n_test, "in_dim": in_dim,
        # Placeholders -- see module docstring.
        "aug": PLACEHOLDER_AUG, "lr": PLACEHOLDER_LR, "wd": PLACEHOLDER_WD,
        "batch_size": PLACEHOLDER_BATCH, "scheduler": PLACEHOLDER_SCHEDULER,
    }
    if args.classifier == "knn":
        config.update(knn_k=args.k, knn_weights=args.weights, knn_metric="cosine")
    else:
        config.update(rf_n_estimators=args.n_estimators, rf_max_depth=args.max_depth,
                       rf_min_samples_leaf=args.min_samples_leaf)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── fit once, no epochs/early-stopping ──────────────────────────────────
    clf = build_classifier(args)
    clf.fit(X_train_scaled, y_train)

    val_proba_raw = clf.predict_proba(X_val_scaled)
    val_probs_np = _expand_proba(val_proba_raw, clf.classes_, n_classes)
    val_preds = val_probs_np.argmax(axis=1)

    val_metrics = {
        "best_epoch": 0,  # no training loop -- key kept for schema compatibility
        "val_macro_f1": float(f1_score(y_val, val_preds, average="macro", zero_division=0)),
        "val_f1_per_class": f1_score(
            y_val, val_preds, average=None, labels=list(range(n_classes)), zero_division=0
        ).tolist(),
        "val_accuracy": float(accuracy_score(y_val, val_preds)),
        "class_names": class_names,
    }
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=2)
    if not args.minimal_outputs:
        np.save(out_dir / "val_probs.npy", val_probs_np)

    print(f"val_macro_f1={val_metrics['val_macro_f1']:.4f}  "
          f"val_accuracy={val_metrics['val_accuracy']:.4f}")

    if args.eval_test:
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
        X_test_scaled = scaler.transform(X_test).astype(np.float32)

        test_proba_raw = clf.predict_proba(X_test_scaled)
        test_probs_np = _expand_proba(test_proba_raw, clf.classes_, n_classes)
        test_preds = test_probs_np.argmax(axis=1)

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

    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
