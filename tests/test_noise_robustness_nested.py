"""Tests for scripts/noise_robustness_nested.py against a tiny fake tree.
Heavy model-loading (_load_byol_backbone/_encode/_load_supervised, which in
real use load/run a real EfficientNet-B0) is monkeypatched to small
deterministic stand-ins -- these tests check the NEW orchestration this
script introduces (nested path resolution, --byol-subdir-name passthrough
honoring config.json's own recorded value, noise injection wiring, the
feature-path's hard noise_level==0 production-match assertion and the
image-path's embedding-check-instead-of-score-assert relaxation), not
generic ML code unchanged from noise_robustness_v2.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import noise_robustness_nested as nrn  # noqa: E402
from backfill_checkpoints_nested import resolve_head_dir, supervised_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import class_names_for  # noqa: E402


# ---------------------------------------------------------------------------
# Pure unit tests -- no model loading at all
# ---------------------------------------------------------------------------

def test_checkpoint_filename_for():
    assert nrn.checkpoint_filename_for("byol") == "byol_model_best.pt"
    assert nrn.checkpoint_filename_for("byol_preciseBN") == "byol_model_best_preciseBN.pt"
    assert nrn.checkpoint_filename_for("anything_else") == "byol_model_best_preciseBN.pt"


def test_train_idx_path_for_final_is_not_legacy(tmp_path):
    """Regression test: every production head's config.json records
    split_mode="final" (f=1.0), which train_head.py reads from
    train_final_idx_f1.npy -- a DIFFERENT file from the legacy
    train_sub_idx_f1.npy this script used to hardcode regardless of
    split_mode. Fitting the StandardScaler on the wrong file's rows
    silently produced a slightly different scaler (same accuracy, but
    macro-F1 off by ~1e-3) instead of an obvious crash."""
    assert (nrn._train_idx_path_for(tmp_path, "final", 1.0)
            == tmp_path / "train_final_idx_f1.npy")
    assert (nrn._train_idx_path_for(tmp_path, "legacy", 1.0)
            == tmp_path / "train_sub_idx_f1.npy")
    assert (nrn._train_idx_path_for(tmp_path, "tuning", 1.0)
            == tmp_path / "train_tuning_idx_f1.npy")


def test_load_train_rows_for_scaler_uses_split_mode_specific_file(tmp_path):
    from suplat.data.label_sets import is_pure_label_set
    byol_dir = tmp_path / "byol"
    byol_dir.mkdir()
    np.save(byol_dir / "train_index.npy", np.arange(20))

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    np.save(splits_dir / "train_sub_idx_f1.npy", np.arange(0, 10))
    np.save(splits_dir / "train_final_idx_f1.npy", np.arange(5, 15))

    labels_full = np.zeros((20, 20), dtype=np.int64)
    labels_full[:, 0] = 1  # all FRI -- is_pure filtering keeps every row
    is_pure = is_pure_label_set(nrn.LABEL_SET)

    legacy_rows = nrn._load_train_rows_for_scaler(byol_dir, splits_dir, labels_full, is_pure,
                                                   "legacy", 1.0)
    final_rows = nrn._load_train_rows_for_scaler(byol_dir, splits_dir, labels_full, is_pure,
                                                  "final", 1.0)
    assert legacy_rows.tolist() == list(range(0, 10))
    assert final_rows.tolist() == list(range(5, 15))
    assert legacy_rows.tolist() != final_rows.tolist()


def test_fit_scaler_uses_stacked_aug_views_when_aug_is_not_off(tmp_path):
    """Regression test: fold 2's Linear heads are trained with
    aug="quart_ext_nonoise" (every other production fold/head is
    aug="off"). train_head.py fits the StandardScaler on ALL K stacked
    augmented views of the train rows in that case, never the clean
    embedding alone -- this script used to always fit on the clean
    embedding regardless of aug, silently producing a different scaler
    (same bug shape as the split_mode mismatch: no crash, just a wrong
    noise_level==0 macro-F1/accuracy)."""
    from suplat.data.label_sets import is_pure_label_set

    byol_dir = tmp_path / "byol"
    byol_dir.mkdir()
    n_total, d = 20, 3
    np.save(byol_dir / "train_index.npy", np.arange(n_total))

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    train_idx = np.arange(0, 10)
    np.save(splits_dir / "train_final_idx_f1.npy", train_idx)

    labels_full = np.zeros((n_total, 20), dtype=np.int64)
    labels_full[:, 0] = 1
    is_pure = is_pure_label_set(nrn.LABEL_SET)

    rng = np.random.default_rng(0)
    clean = rng.normal(size=(n_total, d)).astype(np.float32)
    np.save(byol_dir / "labelled_train_encodings.npy", clean)
    k = 4
    aug_views = rng.normal(loc=5.0, size=(k, n_total, d)).astype(np.float32)
    np.save(byol_dir / "labelled_train_encodings_aug-quart_ext_nonoise.npy", aug_views)

    scaler_off = nrn._fit_scaler(byol_dir, splits_dir, labels_full, is_pure, "final", 1.0, "off")
    scaler_aug = nrn._fit_scaler(byol_dir, splits_dir, labels_full, is_pure, "final", 1.0,
                                  "quart_ext_nonoise")

    expected_off_mean = clean[train_idx].mean(axis=0)
    expected_aug_mean = aug_views[:, train_idx, :].reshape(-1, d).mean(axis=0)
    assert np.allclose(scaler_off.mean_, expected_off_mean)
    assert np.allclose(scaler_aug.mean_, expected_aug_mean)
    assert not np.allclose(scaler_off.mean_, scaler_aug.mean_)


def test_noise_rng_deterministic_and_kind_disjoint():
    r1 = nrn._noise_rng("image", fold=0, level_idx=2)
    r2 = nrn._noise_rng("image", fold=0, level_idx=2)
    assert r1.standard_normal(5).tolist() == r2.standard_normal(5).tolist()

    r_img = nrn._noise_rng("image", fold=1, level_idx=0)
    r_feat = nrn._noise_rng("feature", fold=1, level_idx=0)
    assert r_img.standard_normal(5).tolist() != r_feat.standard_normal(5).tolist()


def test_metrics_shapes_and_values():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = nrn._metrics(y_true, y_pred, ["A", "B"])
    assert m["accuracy"] == pytest.approx(0.75)
    assert json.loads(m["class_names"]) == ["A", "B"]
    assert len(json.loads(m["f1_per_class"])) == 2


def test_assert_matches_production_passes_on_exact_match(tmp_path):
    orig_dir = tmp_path
    np.save(orig_dir / "test_probs.npy", np.array([[0.9, 0.1], [0.2, 0.8]]))
    with open(orig_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.75, "test_accuracy": 0.75}, fh)

    computed = {"macro_f1": 0.75, "accuracy": 0.75}
    nrn._assert_matches_production("label", orig_dir, computed,
                                    np.array([[0.9, 0.1], [0.2, 0.8]]))


def test_assert_matches_production_raises_on_mismatch(tmp_path):
    orig_dir = tmp_path
    with open(orig_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.75, "test_accuracy": 0.75}, fh)

    computed = {"macro_f1": 0.50, "accuracy": 0.50}
    with pytest.raises(AssertionError, match="does not reproduce"):
        nrn._assert_matches_production("label", orig_dir, computed)


def test_check_image_noise0_embeddings_passes_and_logs_score_diff_without_raising(tmp_path, capsys):
    byol_data_dir = tmp_path / "byol"
    byol_data_dir.mkdir()
    stored = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    np.save(byol_data_dir / "test_encodings.npy", stored)
    test_rows = np.array([0, 1, 2])
    enc0 = stored + 1e-6  # per-row rel diff << rel_tol=1e-3

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    with open(orig_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.70, "test_accuracy": 0.70}, fh)
    computed = {"macro_f1": 0.69, "accuracy": 0.695}  # deliberately different -- must NOT raise

    nrn._check_image_noise0_embeddings("label", byol_data_dir, test_rows, enc0, orig_dir, computed)
    out = capsys.readouterr().out
    assert "embedding check" in out
    assert "median=" in out and "p99=" in out and "max=" in out
    assert "not asserted" in out


def test_check_image_noise0_embeddings_cancels_noisy_near_zero_dims_within_a_row(tmp_path):
    """A row with one large, essentially-unchanged dim and a few other
    dims that are individually very noisy in RELATIVE terms (near-zero
    stored value, small absolute diff) must still pass -- the per-row
    vector norm is dominated by the large dim, exactly the failure mode
    an element-wise check (np.isclose) would have wrongly flagged."""
    byol_data_dir = tmp_path / "byol"
    byol_data_dir.mkdir()
    stored = np.array([[1000.0, 1e-5, -2e-5, 3e-5]], dtype=np.float32)
    np.save(byol_data_dir / "test_encodings.npy", stored)
    test_rows = np.array([0])
    # near-zero dims each move by ~1e-4 (huge per-element relative ratio),
    # the large dim barely moves at all -- row norm diff is still tiny
    # relative to the row's own norm (dominated by the 1000.0 entry).
    enc0 = np.array([[1000.01, 1.1e-4, -1.3e-4, 2.0e-4]], dtype=np.float32)

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    with open(orig_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.5, "test_accuracy": 0.5}, fh)
    computed = {"macro_f1": 0.5, "accuracy": 0.5}

    nrn._check_image_noise0_embeddings("label", byol_data_dir, test_rows, enc0, orig_dir, computed)


def test_check_image_noise0_embeddings_raises_and_reports_percentiles_on_mismatch(tmp_path, capsys):
    byol_data_dir = tmp_path / "byol"
    byol_data_dir.mkdir()
    # row 0: identical (rel=0). row 1: entire vector doubled (rel=1.0, way over rel_tol).
    stored = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    np.save(byol_data_dir / "test_encodings.npy", stored)
    test_rows = np.array([0, 1])
    enc0 = np.array([[1.0, 2.0], [6.0, 8.0]], dtype=np.float32)

    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    with open(orig_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.5, "test_accuracy": 0.5}, fh)
    computed = {"macro_f1": 0.5, "accuracy": 0.5}

    with pytest.raises(AssertionError, match="diverge from stored") as exc_info:
        nrn._check_image_noise0_embeddings("label", byol_data_dir, test_rows, enc0, orig_dir, computed)
    msg = str(exc_info.value)
    assert "max per-row rel diff=" in msg
    assert "median=" in msg and "p99=" in msg
    assert "worst row=1" in msg


def test_log_image_noise0_scores_never_raises_on_large_score_mismatch(tmp_path, capsys):
    with open(tmp_path / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": 0.9, "test_accuracy": 0.9}, fh)
    computed = {"macro_f1": 0.1, "accuracy": 0.1}  # huge diff -- must not raise, only log
    nrn._log_image_noise0_scores("label", tmp_path, computed)
    assert "not asserted" in capsys.readouterr().out


def test_add_image_noise_relative_columns_baseline_is_recomputed_noise0():
    rows = [
        {"model": "linear", "sw": 0.0, "fold": 0, "macro_f1": 0.8, "accuracy": 0.8, "noise_level": 0.0},
        {"model": "linear", "sw": 0.0, "fold": 0, "macro_f1": 0.6, "accuracy": 0.65, "noise_level": 0.5},
        {"model": "supervised", "sw": None, "fold": 0, "macro_f1": 0.7, "accuracy": 0.7, "noise_level": 0.0},
    ]
    out = nrn._add_image_noise_relative_columns(rows)
    by_key = {(r["model"], r["noise_level"]): r for r in out}
    assert by_key[("linear", 0.0)]["macro_f1_rel"] == pytest.approx(0.0)
    assert by_key[("linear", 0.5)]["macro_f1_rel"] == pytest.approx(0.6 - 0.8)
    assert by_key[("linear", 0.5)]["accuracy_rel"] == pytest.approx(0.65 - 0.8)
    assert by_key[("supervised", 0.0)]["macro_f1_rel"] == pytest.approx(0.0)


def test_merge_concatenates_fold_parts(tmp_path):
    parts_dir = tmp_path / "_fold_parts"
    parts_dir.mkdir()
    for fold in range(2):
        import pandas as pd
        pd.DataFrame([{"model": "linear", "fold": fold, "noise_level": 0.0, "macro_f1": 0.5}]
                     ).to_csv(parts_dir / f"image_noise_fold{fold}.csv", index=False)

    nrn.merge(tmp_path)
    out = tmp_path / "image_noise.csv"
    assert out.exists()
    import pandas as pd
    assert len(pd.read_csv(out)) == 2


def test_merge_skips_cleanly_when_no_parts(tmp_path, capsys):
    (tmp_path / "_fold_parts").mkdir()
    nrn.merge(tmp_path)
    assert "skipping" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Orchestration tests -- heavy model loading monkeypatched to tiny stand-ins
# ---------------------------------------------------------------------------

N_TEST, N_TRAIN, ENC_DIM, H, W = 6, 10, 4, 3, 3
CLASS_NAMES = class_names_for("initial_pure")  # ['FRI', 'FRII', 'Hybrids', 'Spirals', 'Relaxed doubles']
N_CLASSES = len(CLASS_NAMES)


def _build_data_dir(tmp_path, n_total=30):
    data_dir = tmp_path / "data" / "preprocessed" / "lotss"
    data_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    images = (rng.random((n_total, H, W)) * 255).astype(np.uint8)
    np.save(data_dir / "images_filtered.npy", images)
    labels = np.zeros((n_total, 20), dtype=np.int64)
    labels[:15, 0] = 1   # FRI
    labels[15:, 1] = 1   # FRII
    np.save(data_dir / "labels_filtered.npy", labels)
    return data_dir


def _build_splits(persist_dir, fold, n_total=30):
    splits_dir = persist_dir / "outputs" / "data_splits" / "2" / f"cross_val_{fold}"
    splits_dir.mkdir(parents=True)
    test_idx = np.arange(n_total - N_TEST, n_total)
    train_sub_idx = np.arange(0, N_TRAIN)
    np.save(splits_dir / "test_idx.npy", test_idx)
    np.save(splits_dir / "train_sub_idx_f1.npy", train_sub_idx)
    # production heads are all trained with split_mode="final" (see
    # _build_head_run's cfg), which reads train_final_idx_f1.npy, not the
    # legacy train_sub_idx_f1.npy above -- same content here since this
    # fixture doesn't care about the (legacy vs final) split DIFFERING,
    # only that the right file is read.
    np.save(splits_dir / "train_final_idx_f1.npy", train_sub_idx)
    return test_idx, train_sub_idx


def _build_byol_run_dir(byol_run_dir, byol_subdir_name, n_total=30):
    byol_dir = byol_run_dir / "data" / byol_subdir_name
    byol_dir.mkdir(parents=True)
    rng = np.random.default_rng(1)
    # train_index/test_index: identity mapping (dataset idx == row) for simplicity
    np.save(byol_dir / "train_index.npy", np.arange(n_total - N_TEST))
    np.save(byol_dir / "test_index.npy", np.arange(n_total - N_TEST, n_total))
    np.save(byol_dir / "labelled_train_encodings.npy",
            rng.normal(size=(n_total - N_TEST, ENC_DIM)).astype(np.float32))
    np.save(byol_dir / "test_encodings.npy", rng.normal(size=(N_TEST, ENC_DIM)).astype(np.float32))
    return byol_dir


def _build_head_run(prod_dir, model_name, sw, fold, byol_run_dir, byol_subdir_name,
                     splits_dir, n_classes=N_CLASSES, in_dim=ENC_DIM):
    from train_head import build_head
    run_dir = resolve_head_dir(prod_dir, model_name, sw, fold)
    run_dir.mkdir(parents=True)
    cfg = {"run_dir": str(byol_run_dir), "byol_subdir_name": byol_subdir_name,
           "splits_dir": str(splits_dir), "input": "encoder", "hidden": "", "in_dim": in_dim,
           "n_classes": n_classes, "label_set": "initial_pure", "f": 1.0,
           "split_mode": "final", "aug": "off"}
    with open(run_dir / "config.json", "w") as fh:
        json.dump(cfg, fh)

    torch.manual_seed(0)
    head = build_head(in_dim, [], n_classes)
    torch.save(head.state_dict(), run_dir / "model.pt")
    return run_dir, head, cfg


class _FakeBackbone:
    """Sentinel object -- never actually called, since _encode is
    monkeypatched below to a function that ignores it beyond the identity."""
    pass


def _fake_encode(backbone, images_01, device, batch=256):
    """Deterministic "encoding": flatten each image and take the first
    ENC_DIM pixel values -- a simple function of the actual (possibly
    noisy) images, so noise visibly propagates through to the prediction."""
    flat = images_01.reshape(len(images_01), -1)
    return flat[:, :ENC_DIM].astype(np.float32)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setattr(nrn, "DATA_DIR", _build_data_dir(tmp_path))
    monkeypatch.setattr(nrn, "_load_byol_backbone", lambda *a, **k: _FakeBackbone())
    monkeypatch.setattr(nrn, "_encode", _fake_encode)
    return tmp_path


def test_run_image_noise_level0_matches_production_with_fake_models(fake_env, monkeypatch):
    persist_dir = fake_env
    fold = 0
    _build_splits(persist_dir, fold)
    prod_dir = persist_dir / "outputs" / "final_classifiers"

    # one head (linear, sw=0.0) is enough to exercise the full path.
    monkeypatch.setattr(nrn, "HEAD_MODELS", ["linear"])
    monkeypatch.setattr(nrn, "IMAGE_SW_VALS", [0.0])
    monkeypatch.setattr(nrn, "IMAGE_SIGMAS", [0.0])   # only the hard-check level

    byol_run_dir = persist_dir / "outputs" / "final_byol" / "byol_runs" / "cfgA_sw0.0_f1" / "data_seed_2" / "training_seed_2" / "cross_val_0"
    byol_data_dir = _build_byol_run_dir(byol_run_dir, "byol_preciseBN")
    splits_dir = persist_dir / "outputs" / "data_splits" / "2" / f"cross_val_{fold}"
    run_dir, head, cfg = _build_head_run(prod_dir, "linear", 0.0, fold, byol_run_dir,
                                          "byol_preciseBN", splits_dir)

    # Supervised: monkeypatch _load_supervised/_supervised_predict so the
    # Supervised branch doesn't need a real EfficientNet either.
    sup_dir = supervised_dir(prod_dir, fold)
    sup_dir.mkdir(parents=True)
    with open(sup_dir / "config.json", "w") as fh:
        json.dump({"n_classes": N_CLASSES}, fh)
    (sup_dir / "model.pt").touch()
    monkeypatch.setattr(nrn, "_load_supervised", lambda run_dir, device: (None, {}))

    def fake_supervised_predict(sup_model, images_01, device, is_pure, batch=256):
        n = len(images_01)
        probs = np.tile(np.eye(N_CLASSES)[0] * 0.6 + 0.4 / N_CLASSES, (n, 1))
        preds = probs.argmax(axis=1)
        return probs, preds
    monkeypatch.setattr(nrn, "_supervised_predict", fake_supervised_predict)

    # Derive test_idx/y_test from the REAL _load_test_split() -- avoids
    # guessing which of the fixture's dataset indices survive the
    # is_pure_label_set filter and in what order.
    _, _, _, test_idx, y_true, _ = nrn._load_test_split(persist_dir, fold)
    images_mmap = np.load(nrn.DATA_DIR / "images_filtered.npy")
    test_images_clean = images_mmap[test_idx].astype(np.float32) / 255.0

    # Compute what the REAL head would predict on the clean encoded test
    # images, to build a matching test_metrics.json/test_probs.npy fixture
    # (satisfying the hard noise_level==0 production-match assertion).
    enc = _fake_encode(None, test_images_clean, "cpu")
    # The image path's new noise_level==0 check compares this recomputed
    # `enc` against the STORED byol_preciseBN test_encodings.npy -- in this
    # fixture they must be the identical array (real re-encoding only
    # drifts by ordinary float noise, not an unrelated random fixture), so
    # overwrite _build_byol_run_dir's placeholder random one.
    np.save(byol_data_dir / "test_encodings.npy", enc)
    from sklearn.preprocessing import StandardScaler
    train_rows = np.arange(N_TRAIN)
    clean_train = np.load(byol_data_dir / "labelled_train_encodings.npy")
    scaler = StandardScaler().fit(clean_train[train_rows])
    X_scaled = scaler.transform(enc)
    with torch.no_grad():
        logits = head(torch.from_numpy(X_scaled.astype(np.float32)))
    from suplat.trainer.trainer import predict_from_logits
    probs_t, preds_t = predict_from_logits(logits, is_pure=True)
    np.save(run_dir / "test_probs.npy", probs_t)
    metrics = nrn._metrics(y_true, preds_t, CLASS_NAMES)
    with open(run_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": metrics["macro_f1"], "test_accuracy": metrics["accuracy"]}, fh)

    sup_probs = np.tile(np.eye(N_CLASSES)[0] * 0.6 + 0.4 / N_CLASSES, (N_TEST, 1))
    sup_preds = sup_probs.argmax(axis=1)
    sup_metrics = nrn._metrics(y_true, sup_preds, CLASS_NAMES)
    with open(sup_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": sup_metrics["macro_f1"], "test_accuracy": sup_metrics["accuracy"]}, fh)
    np.save(sup_dir / "test_probs.npy", sup_probs)

    rows = nrn.run_image_noise(prod_dir, "byol_preciseBN", fold, "cpu",
                                global_img_std=0.1, persist_dir=persist_dir)
    assert len(rows) == 2   # 1 head x 1 sigma + 1 supervised x 1 sigma
    assert all(r["noise_level"] == 0.0 for r in rows)


def test_run_feature_noise_honors_config_byol_subdir_over_cli_default(fake_env, monkeypatch):
    """If a run's own config.json records a DIFFERENT byol_subdir_name
    than --byol-subdir, the config.json value must win."""
    persist_dir = fake_env
    fold = 0
    _build_splits(persist_dir, fold)
    prod_dir = persist_dir / "outputs" / "final_classifiers"
    monkeypatch.setattr(nrn, "HEAD_MODELS", ["linear"])
    monkeypatch.setattr(nrn, "FEATURE_SW_VALS", [0.0])
    monkeypatch.setattr(nrn, "FEATURE_SIGMAS", [0.0])

    byol_run_dir = persist_dir / "outputs" / "final_byol" / "byol_runs" / "cfgA_sw0.0_f1" / "data_seed_2" / "training_seed_2" / "cross_val_0"
    # the run's OWN recorded subdir is "byol_other", not the CLI default "byol_preciseBN".
    byol_data_dir = _build_byol_run_dir(byol_run_dir, "byol_other")
    splits_dir = persist_dir / "outputs" / "data_splits" / "2" / f"cross_val_{fold}"
    run_dir, head, cfg = _build_head_run(prod_dir, "linear", 0.0, fold, byol_run_dir,
                                          "byol_other", splits_dir)

    # Derive test_idx/y_test from the REAL _load_test_split(), and the row
    # mapping from the REAL _load_test_rows() -- avoids guessing either.
    _, _, _, test_idx, y_true, _ = nrn._load_test_split(persist_dir, fold)
    test_rows = nrn._load_test_rows(byol_data_dir, test_idx)
    test_clean = np.load(byol_data_dir / "test_encodings.npy")[test_rows]
    train_rows = np.arange(N_TRAIN)
    clean_train = np.load(byol_data_dir / "labelled_train_encodings.npy")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(clean_train[train_rows])
    X_scaled = scaler.transform(test_clean)
    with torch.no_grad():
        logits = head(torch.from_numpy(X_scaled.astype(np.float32)))
    from suplat.trainer.trainer import predict_from_logits
    probs_t, preds_t = predict_from_logits(logits, is_pure=True)
    np.save(run_dir / "test_probs.npy", probs_t)
    metrics = nrn._metrics(y_true, preds_t, CLASS_NAMES)
    with open(run_dir / "test_metrics.json", "w") as fh:
        json.dump({"test_macro_f1": metrics["macro_f1"], "test_accuracy": metrics["accuracy"]}, fh)

    # if the wrong (CLI-default) subdir were used, byol_data_dir would
    # resolve to a nonexistent directory and this would raise instead.
    rows = nrn.run_feature_noise(prod_dir, "byol_preciseBN", fold, "cpu", persist_dir)
    assert len(rows) == 1
    assert rows[0]["noise_level"] == 0.0


def test_main_requires_persist_dir(monkeypatch):
    monkeypatch.delenv("PERSIST_DIR", raising=False)
    sys.argv = ["noise_robustness_nested.py", "--fold", "0"]
    with pytest.raises(SystemExit, match="PERSIST_DIR"):
        nrn.main()


def test_main_requires_fold_unless_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSIST_DIR", str(tmp_path))
    sys.argv = ["noise_robustness_nested.py"]
    with pytest.raises(SystemExit, match="--fold is required"):
        nrn.main()
