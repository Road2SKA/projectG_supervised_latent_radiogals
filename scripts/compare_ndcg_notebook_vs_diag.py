"""
compare_ndcg_notebook_vs_diag.py — reconciles the Section 2.6 nDCG@10 values
reported by notebooks/classification_nested.ipynb (test 0.239, training
0.260, data_seed 2, 5 outer folds, f=1, byol_preciseBN, sw=0, mean over
folds) against scripts/diagnose_train_test_overfit.py's
outputs/dataset_analysis/train_test_overfit/overfit_diag_summary.csv
(test 0.229, training 0.247).

This script documents the resolved mismatch of claude/handover-nested-cv.md
stage 22 -- the notebook's Section 2.6 cell has since been rewritten to
remove both causes found below (the +1e-2 offset, and the train_final ∪
earlystop_final pool) and now calls retrieval.py directly, so it no longer
diverges from the diagnostic; this script is kept as the record of how
that was diagnosed, not as an active reconciliation step.

Starts from the diagnostic script's settings (test = test_projections.npy
within-pool; train = train_final_idx-only pool, size 5469/fold) and
switches towards the notebook's settings (cell 34 of the notebook) one at
a time, then all together:

  switch "pool"   — train pool becomes the FULL labelled_train_projections.npy
                     pool (train_final ∪ earlystop_final, size 6077/fold),
                     with labels read from labelled_train_labels_f1.npy
                     directly (no train_index.npy remapping) — this is
                     exactly what notebook cell 34 (raw JSON lines 5416/5419)
                     does.
  switch "offset" — add +1e-2 to every per-class nDCG value (test AND
                     train) before macro-averaging — this is exactly
                     notebook cell 34's `np.array(_te_ndcg) + 1e-2` /
                     `np.array(_tr_ndcg) + 1e-2` (raw JSON lines 5413/5427).
  switch "both"   — pool + offset together.

Backbone resolution (resolve_run_dir here / selected_run_dir in the
notebook) is identical by construction (both read
grid_byol/selection/selection_v1_fold<fold>.json and glob the same
final_byol/byol_runs/<cfg>_sw*_f* pattern) — verified once at startup by
diffing the resolved path strings, not re-implemented twice by accident.

Usage:
  python scripts/compare_ndcg_notebook_vs_diag.py
  python scripts/compare_ndcg_notebook_vs_diag.py --folds 0 1 2 3 4

Output: prints a table (one row per switch) to stdout; writes
outputs/dataset_analysis/train_test_overfit/compare_ndcg_notebook_vs_diag.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from suplat.eval.retrieval import l2_normalize, macro_ndcg, ndcg_all_classes

sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_train_test_overfit import resolve_run_dir, DEFAULT_DATA_DIR

DEFAULT_OUTPUTS_ROOT = Path("outputs")
DATA_SEED = 2
F_LABEL = 1.0
NDCG_K = 10
FOLDS = [0, 1, 2, 3, 4]


def _fmt_f(f):
    return str(int(f)) if f == int(f) else str(f)


def selected_run_dir_notebook_equiv(outputs_root, fold, sw, f=1.0, tol=1e-9):
    """Re-derivation of notebooks/classification_nested.ipynb's
    `selected_run_dir()` (cell 12), used only to confirm it resolves to the
    SAME directory as scripts/diagnose_train_test_overfit.py's
    resolve_run_dir() -- not used for any of the actual nDCG computation
    below (that always goes through resolve_run_dir so there is exactly
    one resolver in this script)."""
    import json
    import re

    sel_path = outputs_root / "grid_byol" / "selection" / f"selection_v1_fold{fold}.json"
    cfg = json.loads(sel_path.read_text())["selected_config"]
    for cand in sorted(outputs_root.glob(f"final_byol/byol_runs/{cfg}_sw*_f*")):
        m = re.search(r"_sw([\d.]+)_f([\d.]+)", cand.name)
        if not m:
            continue
        if abs(float(m.group(1)) - sw) > tol or abs(float(m.group(2)) - f) > tol:
            continue
        for seed_dir_glob in sorted(cand.glob("data_seed_*")):
            n = int(seed_dir_glob.name.split("_")[-1])
            ts_dir = seed_dir_glob / f"training_seed_{n}"
            if not ts_dir.is_dir():
                continue
            cv_dir = ts_dir / f"cross_val_{fold}"
            return cv_dir if cv_dir.is_dir() else ts_dir
    raise FileNotFoundError(f"No run for fold={fold} cfg={cfg} sw={sw} f={f}")


def load_fold(outputs_root, data_dir, fold, sw=0.0, f=F_LABEL, data_seed=DATA_SEED):
    """Load everything needed for all switches, for one fold:
      - test_proj_n, test_labels            (identical in both scripts)
      - train_final_proj_n, train_final_labels      (diagnostic's train pool)
      - full_pool_proj_n, full_pool_labels   (notebook's train pool)
    """
    cv_dir = resolve_run_dir(outputs_root, fold, sw, f)
    byol_dir = cv_dir / "data" / "byol_preciseBN"

    test_proj = np.load(byol_dir / "test_projections.npy")
    splits_dir = outputs_root / "data_splits" / str(data_seed) / cv_dir.name
    test_labels = np.load(splits_dir / "test_labels.npy")
    test_proj_n = l2_normalize(test_proj)

    # Diagnostic's train pool: train_final_idx only, remapped via train_index.npy
    lab_proj = np.load(byol_dir / "labelled_train_projections.npy")
    train_index = np.load(byol_dir / "train_index.npy")
    index_to_row = {int(idx): row for row, idx in enumerate(train_index)}
    f_str = _fmt_f(f)
    train_final_idx = np.load(splits_dir / f"train_final_idx_f{f_str}.npy")
    rows = np.array([index_to_row[int(i)] for i in train_final_idx], dtype=np.int64)
    labels_full = np.load(data_dir / "labels_filtered.npy")
    train_final_proj_n = l2_normalize(lab_proj[rows])
    train_final_labels = labels_full[train_final_idx]

    # Notebook's train pool: the WHOLE labelled_train_projections.npy pool,
    # labels read directly from labelled_train_labels_f<f>.npy (no remap) --
    # exactly cell 34, raw JSON lines 5416/5419.
    full_pool_labels = np.load(splits_dir / f"labelled_train_labels_f{f_str}.npy")
    full_pool_proj_n = l2_normalize(lab_proj)

    return dict(
        cv_dir=cv_dir,
        test_proj_n=test_proj_n, test_labels=test_labels,
        train_final_proj_n=train_final_proj_n, train_final_labels=train_final_labels,
        full_pool_proj_n=full_pool_proj_n, full_pool_labels=full_pool_labels,
    )


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    ap.add_argument("--k", type=int, default=NDCG_K)
    ap.add_argument("--out-dir", type=Path,
                     default=Path("outputs/dataset_analysis/train_test_overfit"))
    args = ap.parse_args()

    # ── Confirm backbone resolution is identical between the diagnostic's
    #    resolve_run_dir and the notebook's selected_run_dir, for every fold.
    print("Backbone resolution check (resolve_run_dir vs. notebook's selected_run_dir):")
    for fold in args.folds:
        a = resolve_run_dir(args.outputs_root, fold, 0.0, F_LABEL)
        b = selected_run_dir_notebook_equiv(args.outputs_root, fold, 0.0, F_LABEL)
        status = "MATCH" if a == b else "MISMATCH"
        print(f"  fold={fold}: {status}  diag={a}  notebook={b}")
        if a != b:
            sys.exit(f"ERROR: backbone resolution differs for fold={fold} -- "
                      f"this would need to be added as its own switch.")

    per_fold = {fold: load_fold(args.outputs_root, args.data_dir, fold) for fold in args.folds}

    def macro_test(fold_data, offset):
        ndcg = ndcg_all_classes(fold_data["test_proj_n"], fold_data["test_labels"], k=args.k)
        arr = np.asarray(ndcg, dtype=float) + offset
        return macro_ndcg(arr)

    def macro_train(fold_data, pool, offset):
        proj = fold_data["full_pool_proj_n"] if pool == "full" else fold_data["train_final_proj_n"]
        labels = fold_data["full_pool_labels"] if pool == "full" else fold_data["train_final_labels"]
        ndcg = ndcg_all_classes(proj, labels, k=args.k)
        arr = np.asarray(ndcg, dtype=float) + offset
        return macro_ndcg(arr)

    switches = [
        ("diagnostic baseline", "train_final", 0.0),
        ("+ pool (full labelled pool for train)", "full", 0.0),
        ("+ offset (+1e-2 both)", "train_final", 1e-2),
        ("+ pool + offset (all together == notebook)", "full", 1e-2),
    ]

    rows = []
    for label, pool, offset in switches:
        test_vals = [macro_test(per_fold[f], offset) for f in args.folds]
        train_vals = [macro_train(per_fold[f], pool, offset) for f in args.folds]
        test_mean = float(np.mean(test_vals))
        train_mean = float(np.mean(train_vals))
        rows.append(dict(switch=label, test_ndcg=test_mean, train_ndcg=train_mean))

    df = pd.DataFrame(rows)
    base_test, base_train = df.loc[0, "test_ndcg"], df.loc[0, "train_ndcg"]
    df["d_test_vs_baseline"] = df["test_ndcg"] - base_test
    df["d_train_vs_baseline"] = df["train_ndcg"] - base_train

    pd.set_option("display.width", 120)
    print()
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    target_test, target_train = 0.239, 0.260
    final_test, final_train = df.iloc[-1][["test_ndcg", "train_ndcg"]]
    print(f"\nTarget (notebook Section 2.6): test={target_test:.3f}  training={target_train:.3f}")
    print(f"Reproduced (all switches):      test={final_test:.4f}  training={final_train:.4f}")
    ok_test = abs(final_test - target_test) <= 0.001
    ok_train = abs(final_train - target_train) <= 0.001
    if ok_test and ok_train:
        print("MATCH within 0.001 for both test and training.")
    else:
        if not ok_test:
            print(f"  test REMAINS UNEXPLAINED by {final_test - target_test:+.4f}")
        if not ok_train:
            print(f"  training REMAINS UNEXPLAINED by {final_train - target_train:+.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "compare_ndcg_notebook_vs_diag.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
