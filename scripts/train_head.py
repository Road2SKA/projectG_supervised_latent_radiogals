"""
train_head.py — train ONE classifier head configuration on precomputed BYOL
embeddings (encoder or projection), for a single point in a hyperparameter
grid (architecture x input x augmentation x lr x wd x seed). Meant to be
invoked many times, once per grid cell, each with its own --out-dir (e.g.
from a grid-search sbatch array) — this script itself does no sweeping.

Label set is fixed to "initial_pure" (single-label FRI/FRII/Hybrid/Spiral/
Relaxed-double), matching make_val_split.py, which is also what produced
--splits-dir's train_sub_idx.npy / val_idx.npy.

Index bookkeeping (read carefully before changing this script):
  --splits-dir/{train_sub_idx,val_idx}.npy hold DATASET-level indices (into
  the whole images_filtered.npy/labels_filtered.npy array — see
  make_val_split.py). The embedding arrays under --run-dir/data/byol/
  (labelled_train_{projections,encodings}.npy and the *_aug-<name>.npy
  views) are stored in a DIFFERENT order: the order lab_idx was computed in
  during BYOL training/extraction. The only safe way to go from a dataset
  index to its embedding row is via data/byol/train_index.npy (written by
  extract_cv_projections.py), which lists, in order, which dataset index
  each embedding row corresponds to. This script never assumes positional
  alignment between --splits-dir indices and embedding rows.

Test-set files (test_index.npy, test_{projections,encodings}.npy) are only
read when --eval-test is passed (default off, so default behaviour is
unchanged) — and even then, only AFTER training/early-stopping/scaler-fitting
are completely finished, exactly once, on the already-restored best-val-epoch
model. Test data never influences training, model selection, or the scaler.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import apply_label_set, class_names_for

# ── fixed configuration (not swept via CLI — see module docstring) ──────────
LABEL_SET = "initial_pure"
BATCH_SIZE = 256
MAX_EPOCHS = 200
PATIENCE = 20
DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Train one classifier head on precomputed BYOL embeddings."
    )
    ap.add_argument("--run-dir", required=True, type=Path,
                    help="training_seed_N dir containing data/byol/ "
                         "(labelled_train_{projections,encodings}[.npy|_aug-*.npy], "
                         "train_index.npy).")
    ap.add_argument("--splits-dir", required=True, type=Path,
                    help="Dir containing train_sub_idx.npy / val_idx.npy (see make_val_split.py).")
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
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow writing into an --out-dir that already exists.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="Dir containing labels_filtered.npy (default matches "
                         "make_val_split.py's default).")
    ap.add_argument("--eval-test", action="store_true", default=False,
                    help="Also evaluate the restored best-val-epoch model once on "
                         "the test set (test_idx.npy, restricted to initial_pure "
                         "rows) after training finishes, writing test_probs.npy / "
                         "test_metrics.json. Off by default: no change to existing "
                         "outputs or behaviour.")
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
    # separate from the plain val-only grid outputs.
    allowed_roots = [
        (Path(persist_dir) / "outputs" / "grids_seed1").resolve(),
        (Path(persist_dir) / "outputs" / "grids_seed1_test").resolve(),
    ]
    out_dir = args.out_dir.resolve()
    if not any(_path_is_under(out_dir, root) for root in allowed_roots):
        sys.exit(f"ERROR: --out-dir must be inside one of {allowed_roots} (got: {out_dir}).")

    if out_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_dir} already exists. Pass --overwrite to replace it.")

    # ── seeding ───────────────────────────────────────────────────────────────
    # torch: head weight init (below). numpy Generator: minibatch shuffling
    # and (if --aug is on) per-epoch augmented-view sampling, both driven off
    # the same rng so a single --seed fully determines the run.
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ── labels: initial_pure via apply_label_set, same as make_val_split.py ───
    labels_path = args.data_dir / "labels_filtered.npy"
    labels_full = np.load(labels_path)  # (N_total, 20) multi-hot

    # ── splits-dir indices (dataset-level, from make_val_split.py) ────────────
    train_sub_idx = np.load(args.splits_dir / "train_sub_idx.npy")
    val_idx       = np.load(args.splits_dir / "val_idx.npy")

    # ── dataset index -> embedding row, via train_index.npy (never by position) ──
    byol_dir = args.run_dir / "data" / "byol"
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

    train_rows = rows_for(train_sub_idx)
    val_rows   = rows_for(val_idx)

    # ── per-sample class ids, same apply_label_set(...).argmax(axis=1) pattern ──
    # as run_downstream_mlp_es.py. make_val_split.py already dropped any source
    # that isn't exactly single-label among the first 5 columns before writing
    # train_sub_idx/val_idx, so pure_mask below should be all-True; we check
    # that explicitly rather than silently re-filtering, since silently
    # dropping rows here would desync (dataset_idx <-> embedding row) pairs
    # that were already matched up above.
    def pure_classes(dataset_idx):
        labels_sub, pure_mask = apply_label_set(labels_full[dataset_idx], LABEL_SET)
        if not pure_mask.all():
            raise ValueError(
                f"{(~pure_mask).sum()}/{len(dataset_idx)} sources from --splits-dir "
                f"are not '{LABEL_SET}' — expected make_val_split.py to have already "
                "dropped these.")
        return labels_sub.argmax(axis=1)

    y_train = pure_classes(train_sub_idx)
    y_val   = pure_classes(val_idx)
    class_names = class_names_for(LABEL_SET)
    n_classes = len(class_names)

    # ── load embeddings ───────────────────────────────────────────────────────
    feature_name = "encodings" if args.input == "encoder" else "projections"
    clean = np.load(byol_dir / f"labelled_train_{feature_name}.npy").astype(np.float32)

    aug_views = None  # (K, N_train_total, D), only loaded when --aug is on
    if args.aug != "off":
        aug_path = byol_dir / f"labelled_train_{feature_name}_aug-{args.aug}.npy"
        aug_views = np.load(aug_path).astype(np.float32)

    X_train_clean = clean[train_rows]  # (n_train, D) — used to fit the scaler when aug is off
    X_val = clean[val_rows]            # (n_val, D) — val is ALWAYS the clean embedding

    # ── StandardScaler: fit on the training embeddings actually used for
    #    training (every one of the 10 views, stacked, when --aug is on;
    #    just the clean embedding otherwise), then applied to val. ───────────
    scaler = StandardScaler()
    if args.aug == "off":
        scaler.fit(X_train_clean)
    else:
        d = aug_views.shape[-1]
        stacked = aug_views[:, train_rows, :].reshape(-1, d)  # (K * n_train, D)
        scaler.fit(stacked)

    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    in_dim = X_val_scaled.shape[1]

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

    def epoch_train_embeddings():
        """This epoch's (n_train, D) training embeddings. --aug off: the same
        clean array every epoch. --aug on: one independently-drawn view index
        per training image (drawn fresh each call -> each epoch), so the same
        image can see a different view on different epochs."""
        if args.aug == "off":
            return X_train_scaled
        view_choice = rng.integers(0, K, size=n_train)
        return aug_scaled_views[view_choice, train_rows, :]

    # ── config.json — written before training starts so a crashed/timed-out
    #    run still leaves a record of what was attempted ─────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_str = args.hidden.strip()
    hidden_sizes = [int(h) for h in hidden_str.split(",")] if hidden_str else []
    config = {
        "run_dir": str(args.run_dir), "splits_dir": str(args.splits_dir),
        "input": args.input, "hidden": args.hidden, "hidden_sizes": hidden_sizes,
        "aug": args.aug, "lr": args.lr, "wd": args.wd, "seed": args.seed,
        "label_set": LABEL_SET, "class_names": class_names, "n_classes": n_classes,
        "n_train": n_train, "n_val": len(val_rows), "in_dim": in_dim,
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── model / optimiser / loss ──────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_head(in_dim, hidden_sizes, n_classes).to(device)  # random init,
                                                                     # seeded via torch.manual_seed above
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    criterion = nn.CrossEntropyLoss()  # softmax + NLL in one; raw logits in, as usual

    X_val_t = torch.from_numpy(X_val_scaled).to(device)
    y_val_t = torch.from_numpy(y_val).long().to(device)
    y_train_t = torch.from_numpy(y_train).long()  # batched onto device per-minibatch below

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        X_epoch = torch.from_numpy(epoch_train_embeddings())  # (n_train, D), CPU

        # Fresh shuffle each epoch (same rng stream as the view sampling above,
        # so it's deterministic for a given --seed but not the same every run).
        perm = rng.permutation(n_train)

        model.train()
        epoch_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            batch_idx = perm[start:start + BATCH_SIZE]
            xb = X_epoch[batch_idx].to(device)
            yb = y_train_t[batch_idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_idx)
        train_loss = epoch_loss / n_train

        # ── validation: always clean, always the full val set in one pass ────
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_probs_np = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_preds = val_probs_np.argmax(axis=1)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_macro_f1": val_macro_f1,
        })

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} "
                      f"(no improvement for {PATIENCE} epochs).")
                break

    # ── restore best epoch's weights before computing/saving final val outputs ──
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_probs_np = torch.softmax(val_logits, dim=1).cpu().numpy()
    val_preds = val_probs_np.argmax(axis=1)

    val_metrics = {
        "best_epoch": best_epoch,
        "val_macro_f1": float(f1_score(y_val, val_preds, average="macro", zero_division=0)),
        "val_f1_per_class": f1_score(
            y_val, val_preds, average=None, labels=list(range(n_classes)), zero_division=0
        ).tolist(),
        "val_accuracy": float(accuracy_score(y_val, val_preds)),
        "class_names": class_names,
    }

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=2)
    np.save(out_dir / "val_probs.npy", val_probs_np)

    print(f"Best epoch {best_epoch}: val_macro_f1={val_metrics['val_macro_f1']:.4f}  "
          f"val_accuracy={val_metrics['val_accuracy']:.4f}")

    # ── optional: evaluate the restored best-val-epoch model on the test set ──
    # Everything above (training, early stopping, scaler fit) is already
    # fully finished by this point — test data is only ever read from here
    # on, and only once, on `model` as it stands right now (already
    # model.load_state_dict(best_state)'d for the val eval above).
    if args.eval_test:
        test_idx_raw = np.load(args.splits_dir / "test_idx.npy")

        # Unlike train_sub_idx.npy/val_idx.npy (already filtered to
        # initial_pure by make_val_split.py), test_idx.npy is the RAW test
        # split, so here we actively drop non-pure rows rather than assert
        # none exist.
        test_labels_sub, test_pure_mask = apply_label_set(labels_full[test_idx_raw], LABEL_SET)
        test_idx = test_idx_raw[test_pure_mask]
        y_test = test_labels_sub.argmax(axis=1)

        # Dataset index -> embedding row via test_index.npy — a mapping
        # SEPARATE from train_index.npy's (test_{projections,encodings}.npy
        # rows follow the test extraction's own order, not train's). Never
        # assume positional alignment, same rule as train_rows/val_rows above.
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
            test_probs_np = torch.softmax(model(X_test_t), dim=1).cpu().numpy()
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
        np.save(out_dir / "test_probs.npy", test_probs_np)

        print(f"Test: macro_f1={test_metrics['test_macro_f1']:.4f}  "
              f"accuracy={test_metrics['test_accuracy']:.4f}  n_test={test_metrics['n_test']}")

    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
