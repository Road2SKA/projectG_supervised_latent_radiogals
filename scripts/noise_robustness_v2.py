"""
noise_robustness_v2.py — image and feature noise robustness for the v2
production models (Linear probe / MLP1 / MLP2 / Supervised), using the
model.pt checkpoints written by scripts/backfill_checkpoints_v2.py (never
retrained here).

Models / checkpoints (task=wsup, f=1, data_seed=2, training_seed=2 for the
BYOL backbone; the classifier head/Supervised's own training seed is
whatever is recorded in its config.json, currently 1):
  Linear probe : outputs/production_seed2_v2/wsup/linear/sw<sw>_f1_input-encoder/cross_val_<k>/model.pt
  MLP1 (256)   : outputs/production_seed2_v2/wsup/mlp256/sw<sw>_f1/cross_val_<k>/model.pt
  MLP2 (512,256): outputs/production_seed2_v2/wsup/mlp512x256/sw<sw>_f1_input-encoder/cross_val_<k>/model.pt
  Supervised   : outputs/production_seed2_v2/fractions/supervised/f1/cross_val_<k>/model.pt
(resolved the same plain-then-"_input-encoder" way as the v2 notebook's
_v2_resolve_model_dir, verified via each config.json's own "input" field.)

Image noise (sw in {0.0, 0.1} only):
  Gaussian noise added to the uint8 test images (after /255), sigma =
  noise_level * GLOBAL_IMG_STD, where GLOBAL_IMG_STD is the std of the
  WHOLE image corpus (all of images_filtered.npy, after /255) -- the same
  convention scripts/noise_robustness_image_label.py used, NOT a per-image
  std. No clipping (consistent with that script). Heads: the noisy images
  are re-encoded through that fold's own BYOL backbone
  (pd128_..._sw<sw>_f1/.../cross_val_<k>/byol_model_best.pt, eval mode,
  online_encoder only -- the "encoder" input, matching
  extract_raw_embeddings_from_loader's convention) and the resulting
  encoding is fed through the (unchanged) trained head. Supervised: the
  identical noisy images, in [0,1] scale (confirmed scripts/train_supervised.py
  trains on images_filtered.npy/255.0, not a [0,255] model -- no x255
  workaround here).

Feature noise (sw in {0.0, 0.05, 0.1, 0.5, 1.0, 10.0}, heads only):
  Gaussian noise added directly to the RAW (unscaled) test encoder
  embeddings, sigma = noise_level * (per-dimension std of the CLEAN
  TRAINING-FOLD embeddings) -- i.e. exactly scaler.scale_ from the
  StandardScaler train_head.py fits internally (never persisted, so
  recomputed here identically: same clean labelled_train_encodings.npy
  rows, selected via train_index.npy + train_sub_idx_f1.npy, the same
  pairing train_head.py itself uses). The noisy raw embedding is then
  scaler.transform()-ed (never re-fit) and fed through the unchanged head.
  No resolution/occlusion noise (out of scope, per the approved plan).

Same noise realisation for every model at a given (fold, noise_level): one
np.random.default_rng seeded deterministically from (fold, level index),
drawn once and reused across all models evaluated at that cell.

Hard check at noise_level == 0: every model's reproduced macro F1/accuracy
must equal the model's OWN stored production test_metrics.json exactly (to
the same 1e-9 tolerance backfill_checkpoints_v2.py uses) -- this is
asserted before any row is written, not just at the end.

Outputs (one invocation = one fold):
  <out_dir>/_fold_parts/image_noise_fold<k>.csv
  <out_dir>/_fold_parts/feature_noise_fold<k>.csv
  <out_dir>/metadata.json (written once, by whichever invocation runs first
                            and finds it missing -- content is fold-independent)
Run with --merge (no --fold) afterwards to concatenate all 5 folds' parts
into <out_dir>/image_noise.csv and <out_dir>/feature_noise.csv.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set
from suplat.models.byol_models import BYOLEfficientNetB0
from suplat.trainer.trainer import predict_from_logits

from train_head import build_head
from train_supervised import build_model as build_supervised_model

DATA_DIR = ROOT / "data" / "preprocessed" / "lotss"
PROD_DIR = ROOT / "outputs" / "production_seed2_v2"
BYOL_RUNS_ROOT = ROOT / "outputs" / "byol_runs"
SPLITS_ROOT = ROOT / "outputs" / "data_splits" / "2"

HEAD_MODELS = ["linear", "mlp256", "mlp512x256"]
IMAGE_SW_VALS = [0.0, 0.1]
FEATURE_SW_VALS = [0.0, 0.05, 0.1, 0.5, 1.0, 10.0]
IMAGE_SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
FEATURE_SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0]
LABEL_SET = "initial_pure"
BASE_SEED = 20261204   # arbitrary fixed constant, only needs to be stable run-to-run


# ---------------------------------------------------------------------------
# Resolution / config helpers
# ---------------------------------------------------------------------------

def _resolve_head_dir(model, sw, fold):
    base_dir = PROD_DIR / "wsup" / model
    suffix_base = f"sw{sw}_f1"
    for suffix in ("", "_input-encoder"):
        cand = base_dir / f"{suffix_base}{suffix}" / f"cross_val_{fold}"
        cfg_path = cand / "config.json"
        if cfg_path.exists() and json.load(open(cfg_path)).get("input") == "encoder":
            return cand
    raise FileNotFoundError(f"No encoder-input run for model={model} sw={sw} fold={fold} "
                             f"under {base_dir}")


def _supervised_dir(fold):
    d = PROD_DIR / "fractions" / "supervised" / "f1" / f"cross_val_{fold}"
    if not d.exists():
        raise FileNotFoundError(f"No supervised run at {d}")
    return d


def _require_checkpoint(run_dir, label):
    ckpt = run_dir / "model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"{label}: missing {ckpt} -- run scripts/backfill_checkpoints_v2.py first.")
    return ckpt


def _metrics(y_true, y_pred, class_names):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_class": json.dumps(
            f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))),
                     zero_division=0).tolist()),
        "class_names": json.dumps(class_names),
    }


def _assert_matches_production(label, orig_dir, computed, test_probs_computed=None):
    """Hard check for noise_level == 0: computed metrics must equal the
    run's own stored test_metrics.json (and, if given, test_probs.npy)."""
    orig = json.load(open(orig_dir / "test_metrics.json"))
    f1_diff = abs(orig["test_macro_f1"] - computed["macro_f1"])
    acc_diff = abs(orig["test_accuracy"] - computed["accuracy"])
    if f1_diff > 1e-9 or acc_diff > 1e-9:
        raise AssertionError(
            f"[{label}] noise_level=0 does not reproduce production test_metrics.json: "
            f"f1_diff={f1_diff:.3e} acc_diff={acc_diff:.3e} (tolerance 1e-9). "
            f"orig={orig['test_macro_f1']!r}/{orig['test_accuracy']!r} "
            f"computed={computed['macro_f1']!r}/{computed['accuracy']!r}")
    if test_probs_computed is not None:
        orig_probs = np.load(orig_dir / "test_probs.npy")
        max_diff = float(np.max(np.abs(orig_probs - test_probs_computed)))
        if max_diff >= 1e-6:
            raise AssertionError(
                f"[{label}] noise_level=0 test_probs.npy max abs diff={max_diff:.3e} "
                f"(tolerance 1e-6)")
    print(f"    [level=0 check OK] {label}: f1_diff={f1_diff:.2e} acc_diff={acc_diff:.2e}")


# ---------------------------------------------------------------------------
# Data loading shared across models
# ---------------------------------------------------------------------------

def _load_test_split(fold):
    labels_full = np.load(DATA_DIR / "labels_filtered.npy")
    is_pure = is_pure_label_set(LABEL_SET)
    class_names = class_names_for(LABEL_SET)
    splits_dir = SPLITS_ROOT / f"cross_val_{fold}"
    test_idx_raw = np.load(splits_dir / "test_idx.npy")
    test_idx, y_test = filter_dataset_rows(labels_full, test_idx_raw, LABEL_SET, is_pure,
                                            assert_filtered=False)
    return labels_full, is_pure, class_names, test_idx, y_test


def _load_train_rows_for_scaler(byol_dir, splits_dir, labels_full, is_pure):
    """Reproduces train_head.py's train_rows/X_train_clean derivation exactly
    (--f 1, --aug off path), so StandardScaler.fit() here is identical to
    the one train_head.py fit internally (and discarded) during training."""
    train_index = np.load(byol_dir / "train_index.npy")
    index_to_row = {int(idx): row for row, idx in enumerate(train_index)}
    train_sub_idx_raw = np.load(splits_dir / "train_sub_idx_f1.npy")
    train_sub_idx, _ = filter_dataset_rows(labels_full, train_sub_idx_raw, LABEL_SET, is_pure,
                                            assert_filtered=False)
    return np.array([index_to_row[int(i)] for i in train_sub_idx], dtype=np.int64)


def _load_test_rows(byol_dir, test_idx):
    test_index = np.load(byol_dir / "test_index.npy")
    test_index_to_row = {int(idx): row for row, idx in enumerate(test_index)}
    return np.array([test_index_to_row[int(i)] for i in test_idx], dtype=np.int64)


def _fit_scaler(byol_dir, splits_dir, labels_full, is_pure):
    train_rows = _load_train_rows_for_scaler(byol_dir, splits_dir, labels_full, is_pure)
    clean = np.load(byol_dir / "labelled_train_encodings.npy").astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(clean[train_rows])
    return scaler


def _load_byol_backbone(sw, fold, device):
    run_name = f"pd128_qext_v1_wd1e-3_lrconst_sw{sw}_f1"
    ckpt_path = (BYOL_RUNS_ROOT / run_name / "data_seed_2" / "training_seed_2"
                 / f"cross_val_{fold}" / "byol_model_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"BYOL checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = BYOLEfficientNetB0(
        projection_dim=cfg.get("projection_dim", 128),
        hidden_dim=cfg.get("hidden_dim", 4096),
        feature_compression_mode=cfg.get("projector", "mlp"),
    )
    state = ckpt["model_state_dict"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


def _load_head(run_dir, device):
    cfg = json.load(open(run_dir / "config.json"))
    hidden_sizes = [int(h) for h in cfg["hidden"].split(",")] if cfg["hidden"].strip() else []
    model = build_head(cfg["in_dim"], hidden_sizes, cfg["n_classes"])
    state = torch.load(_require_checkpoint(run_dir, run_dir.name), map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg


def _load_supervised(run_dir, device):
    cfg = json.load(open(run_dir / "config.json"))
    model = build_supervised_model(cfg["n_classes"])
    state = torch.load(_require_checkpoint(run_dir, "supervised"), map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg


@torch.no_grad()
def _encode(backbone, images_01, device, batch=256):
    """images_01: (N, H, W) float32 in [0,1]. Returns (N, 1280) encoder output."""
    out = []
    for i in range(0, len(images_01), batch):
        x = torch.from_numpy(images_01[i:i + batch]).unsqueeze(1).float().to(device)
        out.append(backbone.online_encoder(x).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def _head_predict(head_model, X_scaled, device, is_pure):
    x = torch.from_numpy(X_scaled.astype(np.float32)).to(device)
    probs, preds = predict_from_logits(head_model(x), is_pure)
    return probs, preds


@torch.no_grad()
def _supervised_predict(sup_model, images_01, device, is_pure, batch=256):
    all_probs = []
    for i in range(0, len(images_01), batch):
        x = torch.from_numpy(images_01[i:i + batch]).unsqueeze(1).float().to(device)
        probs, _ = predict_from_logits(sup_model(x), is_pure)
        all_probs.append(probs)
    probs = np.concatenate(all_probs, axis=0)
    preds = probs.argmax(axis=1) if is_pure else (probs >= 0.5).astype(np.float32)
    return probs, preds


def _noise_rng(kind, fold, level_idx):
    """Deterministic per-(fold, level) seed, shared across every model
    evaluated at that cell -- so all models see literally the same noise
    draw. `kind` keeps image-noise and feature-noise seed streams disjoint
    from each other (different shapes anyway, but avoids any possible
    confusion if that ever changes)."""
    kind_tag = {"image": 1, "feature": 2}[kind]
    seed = BASE_SEED + kind_tag * 1_000_000 + fold * 1000 + level_idx
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Image noise
# ---------------------------------------------------------------------------

def run_image_noise(fold, device, global_img_std):
    labels_full, is_pure, class_names, test_idx, y_test = _load_test_split(fold)
    images_mmap = np.load(DATA_DIR / "images_filtered.npy", mmap_mode="r")
    test_images_clean = images_mmap[test_idx].astype(np.float32) / 255.0  # (n_test, H, W), [0,1]

    rows = []

    # ── Heads ──────────────────────────────────────────────────────────────
    for model_name in HEAD_MODELS:
        for sw in IMAGE_SW_VALS:
            head_dir = _resolve_head_dir(model_name, sw, fold)
            cfg = json.load(open(head_dir / "config.json"))
            byol_run_dir = Path(cfg["run_dir"])
            byol_data_dir = byol_run_dir / "data" / "byol"
            splits_dir = Path(cfg["splits_dir"])

            backbone = _load_byol_backbone(sw, fold, device)
            head_model, _ = _load_head(head_dir, device)
            scaler = _fit_scaler(byol_data_dir, splits_dir, labels_full, is_pure)

            label_base = f"{model_name} sw={sw} fold={fold}"
            for level_idx, sigma in enumerate(IMAGE_SIGMAS):
                if sigma == 0.0:
                    noisy_images = test_images_clean
                else:
                    rng = _noise_rng("image", fold, level_idx)
                    noise = rng.standard_normal(test_images_clean.shape).astype(np.float32)
                    noisy_images = test_images_clean + sigma * global_img_std * noise

                enc = _encode(backbone, noisy_images, device)
                X_scaled = scaler.transform(enc)
                probs, preds = _head_predict(head_model, X_scaled, device, is_pure)
                m = _metrics(y_test, preds, class_names)

                if sigma == 0.0:
                    _assert_matches_production(f"{label_base} [image]", head_dir, m, probs)

                rows.append({"model": model_name, "sw": sw, "fold": fold,
                             "noise_type": "image", "noise_level": sigma, **m})
            print(f"  [image] {label_base} done", flush=True)

    # ── Supervised ─────────────────────────────────────────────────────────
    sup_dir = _supervised_dir(fold)
    sup_model, _ = _load_supervised(sup_dir, device)
    label_base = f"supervised fold={fold}"
    for level_idx, sigma in enumerate(IMAGE_SIGMAS):
        if sigma == 0.0:
            noisy_images = test_images_clean
        else:
            rng = _noise_rng("image", fold, level_idx)
            noise = rng.standard_normal(test_images_clean.shape).astype(np.float32)
            noisy_images = test_images_clean + sigma * global_img_std * noise

        probs, preds = _supervised_predict(sup_model, noisy_images, device, is_pure)
        m = _metrics(y_test, preds, class_names)

        if sigma == 0.0:
            _assert_matches_production(f"{label_base} [image]", sup_dir, m, probs)

        rows.append({"model": "supervised", "sw": None, "fold": fold,
                     "noise_type": "image", "noise_level": sigma, **m})
    print(f"  [image] {label_base} done", flush=True)

    return rows


# ---------------------------------------------------------------------------
# Feature noise
# ---------------------------------------------------------------------------

def run_feature_noise(fold, device):
    labels_full, is_pure, class_names, test_idx, y_test = _load_test_split(fold)

    rows = []
    for model_name in HEAD_MODELS:
        for sw in FEATURE_SW_VALS:
            head_dir = _resolve_head_dir(model_name, sw, fold)
            cfg = json.load(open(head_dir / "config.json"))
            byol_run_dir = Path(cfg["run_dir"])
            byol_data_dir = byol_run_dir / "data" / "byol"
            splits_dir = Path(cfg["splits_dir"])

            head_model, _ = _load_head(head_dir, device)
            scaler = _fit_scaler(byol_data_dir, splits_dir, labels_full, is_pure)
            feat_std = scaler.scale_.astype(np.float32)   # per-dim std of clean train encodings

            test_rows = _load_test_rows(byol_data_dir, test_idx)
            test_clean = np.load(byol_data_dir / "test_encodings.npy").astype(np.float32)
            X_test_raw = test_clean[test_rows]

            label_base = f"{model_name} sw={sw} fold={fold}"
            for level_idx, sigma in enumerate(FEATURE_SIGMAS):
                if sigma == 0.0:
                    X_noisy_raw = X_test_raw
                else:
                    rng = _noise_rng("feature", fold, level_idx)
                    noise = rng.standard_normal(X_test_raw.shape).astype(np.float32)
                    X_noisy_raw = X_test_raw + sigma * feat_std * noise

                X_scaled = scaler.transform(X_noisy_raw)
                probs, preds = _head_predict(head_model, X_scaled, device, is_pure)
                m = _metrics(y_test, preds, class_names)

                if sigma == 0.0:
                    _assert_matches_production(f"{label_base} [feature]", head_dir, m, probs)

                rows.append({"model": model_name, "sw": sw, "fold": fold,
                             "noise_type": "feature", "noise_level": sigma, **m})
            print(f"  [feature] {label_base} done", flush=True)

    return rows


# ---------------------------------------------------------------------------
# Metadata + merge
# ---------------------------------------------------------------------------

def _write_metadata(out_dir, global_img_std):
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        return
    meta = {
        "image_noise": {
            "formula": "noisy = clean_image/255 + noise_level * GLOBAL_IMG_STD * N(0,1)",
            "global_img_std": global_img_std,
            "global_img_std_definition": "std of the entire images_filtered.npy corpus "
                                          "after /255 (NOT per-image)",
            "clipping": False,
            "levels": IMAGE_SIGMAS,
            "sw_values": IMAGE_SW_VALS,
        },
        "feature_noise": {
            "formula": "noisy_raw = clean_raw_encoding + noise_level * "
                       "per_dim_std(clean_training_fold_encodings) * N(0,1)",
            "clipping": False,
            "levels": FEATURE_SIGMAS,
            "sw_values": FEATURE_SW_VALS,
        },
        "noise_seed_scheme": "np.random.default_rng(BASE_SEED + kind*1e6 + fold*1000 + level_idx); "
                              "shared across all models at a given (fold, level) cell",
        "base_seed": BASE_SEED,
        "level_0_check": "every model's noise_level=0 result is asserted (hard error, not just "
                          "logged) to match its own production test_metrics.json "
                          "(macro F1 / accuracy to 1e-9) and test_probs.npy (max abs diff < 1e-6) "
                          "before any row is written.",
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {meta_path}")


def merge(out_dir):
    parts_dir = out_dir / "_fold_parts"
    for noise_type in ("image", "feature"):
        parts = sorted(parts_dir.glob(f"{noise_type}_noise_fold*.csv"))
        if not parts:
            print(f"No {noise_type}_noise fold parts found under {parts_dir}, skipping.")
            continue
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out_path = out_dir / f"{noise_type}_noise.csv"
        df.to_csv(out_path, index=False)
        print(f"Merged {len(parts)} fold file(s) -> {out_path}  ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=range(5))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "noise_robustness_v2")
    ap.add_argument("--skip-image", action="store_true")
    ap.add_argument("--skip-feature", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--merge", action="store_true",
                     help="Instead of computing a fold, concatenate all existing "
                          "_fold_parts/*.csv into the final image_noise.csv / "
                          "feature_noise.csv.")
    args = ap.parse_args()

    if args.merge:
        merge(args.out_dir)
        return

    if args.fold is None:
        sys.exit("ERROR: --fold is required unless --merge is given.")

    device = torch.device(args.device if args.device
                           else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}", flush=True)

    out_dir = args.out_dir
    parts_dir = out_dir / "_fold_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(DATA_DIR / "images_filtered.npy").astype(np.float32) / 255.0
    global_img_std = float(images.std())
    del images
    _write_metadata(out_dir, global_img_std)

    if not args.skip_image:
        print(f"\n── Image noise, fold {args.fold} ──", flush=True)
        image_rows = run_image_noise(args.fold, device, global_img_std)
        pd.DataFrame(image_rows).to_csv(parts_dir / f"image_noise_fold{args.fold}.csv", index=False)
        print(f"Saved {parts_dir / f'image_noise_fold{args.fold}.csv'}  ({len(image_rows)} rows)")

    if not args.skip_feature:
        print(f"\n── Feature noise, fold {args.fold} ──", flush=True)
        feature_rows = run_feature_noise(args.fold, device)
        pd.DataFrame(feature_rows).to_csv(parts_dir / f"feature_noise_fold{args.fold}.csv", index=False)
        print(f"Saved {parts_dir / f'feature_noise_fold{args.fold}.csv'}  ({len(feature_rows)} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
