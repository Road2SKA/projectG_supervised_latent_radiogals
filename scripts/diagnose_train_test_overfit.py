"""
diagnose_train_test_overfit.py — is the nested-CV sw=10 train/test nDCG@10
gap (train 0.535 vs test 0.240, despite 0.98 train/test pairwise-distance
overlap) label memorisation in the BYOL friend loss, or an artefact of
unequal pool sizes between train_final and test?

For every (fold, sw) at f=1 -- fold resolved via that fold's own
grid_byol/selection/selection_v1_fold<fold>.json config, same resolution
as notebooks/classification_nested.ipynb's `selected_run_dir()` -- loads
byol_preciseBN L2-normalised projections and runs four tests, all using
the SAME nDCG@10 definition as the notebook's figure (now shared via
src/suplat/eval/retrieval.py's `ndcg_all_classes`/`ndcg_at_k`, moved out
of the notebook so this script and the notebook can never silently
diverge):

  1. Pool-size control: subsample train_final down to the test-set size
     (--n-draws random draws, no replacement), within-pool nDCG@10 (self
     excluded) each draw. Compared against test's own within-pool nDCG@10.
     If train_final's advantage is mostly pool-size, the size-matched
     train subsample's nDCG@10 should drop close to the test value.

  2. Cross retrieval: test queries against the train_final pool using
     TRAIN labels (cross-pool, no self-pair to exclude) vs. train_final
     queries against that same pool excluding self (same-pool). A big
     gap between these two directions, on the IDENTICAL reference pool,
     shows the pool looks different depending on who is querying it --
     a signature of the backbone treating train/test asymmetrically.

  3. Memorisation: earlystop_final (labels NEVER seen by the friend loss,
     even for sw>0 -- see claude/handover-nested-cv.md stage 10) within-
     pool nDCG@10, vs. a size-matched train_final subsample's within-pool
     nDCG@10. Both splits are drawn from the exact same labelled-pool
     construction (same fold, same fraction), so composition/difficulty
     confounds that could affect test (1) are controlled far better here
     -- the only systematic difference between them is that train_final's
     labels directly supervised the backbone and earlystop_final's never
     did. A gap that survives size-matching here is a positive signature
     of memorisation specifically, not just "bigger pool helps".

  4. Local distances: per point, cosine distance (1 - cosine similarity)
     to its k-th nearest same-class neighbour, within each split's own
     pool, each split size-matched down to the smallest of the three
     (--n-draws draws, averaged). An absolute embedding-space distance,
     not a ranking metric -- catches degenerate over-clustering (points
     collapsing almost on top of each other) that nDCG's rank-only view
     could miss or that pool-size effects alone would not produce.

Usage:
  python scripts/diagnose_train_test_overfit.py
  python scripts/diagnose_train_test_overfit.py --folds 0 1 --sw-values 10
  python scripts/diagnose_train_test_overfit.py --dry-run

Output (under --out-dir, default outputs/dataset_analysis/train_test_overfit/):
  overfit_diag_per_fold.csv   — one row per (fold, sw)
  overfit_diag_summary.csv    — one row per sw, mean + fold spread (std) over folds
  overfit_diag.png            — 4 panels (one per test), x-axis sw, mean +/- fold std
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from suplat.eval.retrieval import (
    kth_same_class_distance,
    l2_normalize,
    macro_ndcg,
    ndcg_all_classes,
    ndcg_at_k,
)

DEFAULT_DATA_DIR = Path("/users/mbredber/p3_SUPLAT/data/preprocessed/lotss")
DEFAULT_OUTPUTS_ROOT = Path("outputs")
DEFAULT_OUT_DIR = Path("outputs/dataset_analysis/train_test_overfit")
DATA_SEED = 2
F_LABEL = 1.0
NDCG_K = 10
LOCAL_DIST_K = 10
SW_VALUES = [0.0, 0.05, 0.1, 0.5, 1.0, 10.0]
FOLDS = [0, 1, 2, 3, 4]


def _fmt_f(f):
    return str(int(f)) if f == int(f) else str(f)


def resolve_run_dir(outputs_root, fold, sw, f=1.0, tol=1e-9):
    """Resolve fold's own cross_val_<fold> BYOL run dir at (sw, f), via
    that fold's grid_byol/selection/selection_v1_fold<fold>.json config --
    the same resolution notebooks/classification_nested.ipynb's
    `selected_run_dir()` performs (globbed, never a hand-built suffix,
    since sw floats format inconsistently and sw>0 configs carry an
    extra "_labelfix" suffix sw=0.0 configs don't)."""
    sel_path = outputs_root / "grid_byol" / "selection" / f"selection_v1_fold{fold}.json"
    cfg = json.loads(sel_path.read_text())["selected_config"]
    for cand in sorted(outputs_root.glob(f"final_byol/byol_runs/{cfg}_sw*_f*")):
        m = re.search(r"_sw([\d.]+)_f([\d.]+)", cand.name)
        if not m:
            continue
        if abs(float(m.group(1)) - sw) > tol or abs(float(m.group(2)) - f) > tol:
            continue
        for ds_dir in sorted(cand.glob("data_seed_*")):
            n = int(ds_dir.name.split("_")[-1])
            ts_dir = ds_dir / f"training_seed_{n}"
            if not ts_dir.is_dir():
                continue
            cv_dir = ts_dir / f"cross_val_{fold}"
            return cv_dir if cv_dir.is_dir() else ts_dir
    raise FileNotFoundError(f"No final_byol run for fold={fold} cfg={cfg} sw={sw} f={f}")


def load_fold_sw_splits(outputs_root, data_dir, fold, sw, f=1.0, data_seed=DATA_SEED):
    """Load L2-normalised byol_preciseBN projections + 20-col multi-hot
    labels for train_final / earlystop_final / test, for one (fold, sw).

    train_final_idx_f{f}.npy / earlystop_final_idx_f{f}.npy (under
    outputs/data_splits/<seed>/cross_val_<fold>/) hold DATASET-level
    indices (into labels_filtered.npy), not embedding rows -- mapped to
    rows in labelled_train_projections.npy via that run's own
    data/byol_preciseBN/train_index.npy, exactly as scripts/train_head.py
    does (never by position). test_projections.npy / test_labels.npy are
    already row-aligned with each other (no such mapping needed there).

    Returns None if any required file is missing for this (fold, sw).
    """
    cv_dir = resolve_run_dir(outputs_root, fold, sw, f)
    byol_dir = cv_dir / "data" / "byol_preciseBN"

    lab_proj_path = byol_dir / "labelled_train_projections.npy"
    test_proj_path = byol_dir / "test_projections.npy"
    train_index_path = byol_dir / "train_index.npy"
    if not (lab_proj_path.exists() and test_proj_path.exists() and train_index_path.exists()):
        return None

    splits_dir = outputs_root / "data_splits" / str(data_seed) / cv_dir.name
    f_str = _fmt_f(f)
    train_final_path = splits_dir / f"train_final_idx_f{f_str}.npy"
    earlystop_final_path = splits_dir / f"earlystop_final_idx_f{f_str}.npy"
    test_labels_path = splits_dir / "test_labels.npy"
    if not (train_final_path.exists() and earlystop_final_path.exists() and test_labels_path.exists()):
        return None

    lab_proj = np.load(lab_proj_path)
    test_proj = np.load(test_proj_path)
    train_index = np.load(train_index_path)
    index_to_row = {int(idx): row for row, idx in enumerate(train_index)}

    def rows_for(dataset_idx):
        return np.array([index_to_row[int(i)] for i in dataset_idx], dtype=np.int64)

    train_final_idx = np.load(train_final_path)
    earlystop_final_idx = np.load(earlystop_final_path)
    labels_full = np.load(data_dir / "labels_filtered.npy")

    train_final_proj = l2_normalize(lab_proj[rows_for(train_final_idx)])
    earlystop_final_proj = l2_normalize(lab_proj[rows_for(earlystop_final_idx)])
    test_proj_n = l2_normalize(test_proj)

    train_final_labels = labels_full[train_final_idx]
    earlystop_final_labels = labels_full[earlystop_final_idx]
    test_labels = np.load(test_labels_path)
    if test_labels.shape[0] != test_proj_n.shape[0]:
        return None

    return dict(
        train_final=(train_final_proj, train_final_labels),
        earlystop_final=(earlystop_final_proj, earlystop_final_labels),
        test=(test_proj_n, test_labels),
    )


def _subsample(proj, labels, size, rng):
    if size >= len(proj):
        return proj, labels
    idx = rng.choice(len(proj), size=size, replace=False)
    return proj[idx], labels[idx]


def pool_size_control(train_final, test, rng, n_draws=20, k=NDCG_K):
    """Test 1: subsample train_final to test size, within-pool nDCG@10."""
    train_proj, train_labels = train_final
    test_proj, test_labels = test
    test_within = macro_ndcg(ndcg_all_classes(test_proj, test_labels, k=k))

    draws = []
    for _ in range(n_draws):
        sub_proj, sub_labels = _subsample(train_proj, train_labels, len(test_proj), rng)
        draws.append(macro_ndcg(ndcg_all_classes(sub_proj, sub_labels, k=k)))
    draws = np.array(draws)
    return dict(
        test_within=test_within,
        train_matched_mean=float(draws.mean()),
        train_matched_std=float(draws.std(ddof=1)) if len(draws) > 1 else 0.0,
    )


def cross_retrieval(train_final, test, k=NDCG_K):
    """Test 2: test-queries-vs-train_final-pool (cross) vs. train_final
    queries against that same pool excluding self (same-pool)."""
    train_proj, train_labels = train_final
    test_proj, test_labels = test

    sim_cross = test_proj @ train_proj.T  # (n_test, n_train), no self-pairs to mask
    ndcg_cross = ndcg_at_k(sim_cross, test_labels, train_labels, k=k, self_adjust=False)

    ndcg_train_within = ndcg_all_classes(train_proj, train_labels, k=k)

    return dict(
        test_to_train=macro_ndcg(ndcg_cross),
        train_within=macro_ndcg(ndcg_train_within),
    )


def memorisation_check(earlystop_final, train_final, rng, n_draws=20, k=NDCG_K):
    """Test 3: earlystop_final (never in the friend loss) within-pool
    nDCG@10 vs. a size-matched train_final subsample's within-pool nDCG@10."""
    es_proj, es_labels = earlystop_final
    train_proj, train_labels = train_final
    es_within = macro_ndcg(ndcg_all_classes(es_proj, es_labels, k=k))

    draws = []
    for _ in range(n_draws):
        sub_proj, sub_labels = _subsample(train_proj, train_labels, len(es_proj), rng)
        draws.append(macro_ndcg(ndcg_all_classes(sub_proj, sub_labels, k=k)))
    draws = np.array(draws)
    return dict(
        earlystop_within=es_within,
        train_matched_mean=float(draws.mean()),
        train_matched_std=float(draws.std(ddof=1)) if len(draws) > 1 else 0.0,
    )


def local_distances(splits, rng, n_draws=20, k=LOCAL_DIST_K):
    """Test 4: per-point distance to the k-th nearest same-class neighbour,
    within each split's own pool, each size-matched to the smallest split."""
    target_size = min(len(proj) for proj, _ in splits.values())
    out = {}
    for name, (proj, labels) in splits.items():
        draws = []
        for _ in range(n_draws):
            sub_proj, sub_labels = _subsample(proj, labels, target_size, rng)
            draws.append(macro_ndcg(kth_same_class_distance(sub_proj, sub_labels, k=k)))
        draws = np.array(draws)
        out[f"{name}_mean"] = float(draws.mean())
        out[f"{name}_std"] = float(draws.std(ddof=1)) if len(draws) > 1 else 0.0
    out["matched_size"] = target_size
    return out


def run_one(outputs_root, data_dir, fold, sw, rng, n_draws, k):
    splits = load_fold_sw_splits(outputs_root, data_dir, fold, sw, f=F_LABEL)
    if splits is None:
        return None

    train_final = splits["train_final"]
    earlystop_final = splits["earlystop_final"]
    test = splits["test"]

    row = dict(fold=fold, sw=sw,
               n_train_final=len(train_final[0]),
               n_earlystop_final=len(earlystop_final[0]),
               n_test=len(test[0]))

    t1 = pool_size_control(train_final, test, rng, n_draws=n_draws, k=k)
    row.update({f"t1_{key}": val for key, val in t1.items()})

    t2 = cross_retrieval(train_final, test, k=k)
    row.update({f"t2_{key}": val for key, val in t2.items()})

    t3 = memorisation_check(earlystop_final, train_final, rng, n_draws=n_draws, k=k)
    row.update({f"t3_{key}": val for key, val in t3.items()})

    t4 = local_distances(dict(train_final=train_final,
                                    earlystop_final=earlystop_final,
                                    test=test),
                               rng, n_draws=n_draws, k=LOCAL_DIST_K)
    row.update({f"t4_{key}": val for key, val in t4.items()})

    return row


def make_figure(per_fold_df, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("t1_test_within", "t1_train_matched_mean", "Test 1: pool-size control",
         "test within-pool", "train_final (test-size-matched)"),
        ("t2_train_within", "t2_test_to_train", "Test 2: cross retrieval",
         "train_final within-pool", "test -> train_final"),
        ("t3_earlystop_within", "t3_train_matched_mean", "Test 3: memorisation",
         "earlystop_final within-pool", "train_final (earlystop-size-matched)"),
        ("t4_test_mean", "t4_train_final_mean", "Test 4: local distance (lower = tighter)",
         "test", "train_final"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (col_a, col_b, title, label_a, label_b) in zip(axes.flat, panels):
        g = per_fold_df.groupby("sw")
        for col, label, marker in [(col_a, label_a, "o"), (col_b, label_b, "s")]:
            mean = g[col].mean()
            std = g[col].std(ddof=0).fillna(0.0)
            ax.errorbar(mean.index, mean.values, yerr=std.values,
                         marker=marker, label=label, capsize=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("$w_{sup}$")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("Train/test overfit diagnostics (mean +/- fold std)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    ap.add_argument("--sw-values", type=float, nargs="+", default=SW_VALUES)
    ap.add_argument("--n-draws", type=int, default=20)
    ap.add_argument("--k", type=int, default=NDCG_K)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                     help="Print the (fold, sw) cells that would be processed and exit, "
                          "without loading any projections or writing any output.")
    args = ap.parse_args()

    if args.dry_run:
        print(f"[DRY RUN] outputs_root={args.outputs_root}  data_dir={args.data_dir}  "
              f"out_dir={args.out_dir}")
        for fold in args.folds:
            for sw in args.sw_values:
                try:
                    cv_dir = resolve_run_dir(args.outputs_root, fold, sw, f=F_LABEL)
                    print(f"[DRY RUN] fold={fold} sw={sw:g} -> {cv_dir}")
                except FileNotFoundError as e:
                    print(f"[DRY RUN] fold={fold} sw={sw:g} -> NOT FOUND ({e})")
        print(f"[DRY RUN] would run {len(args.folds)} folds x {len(args.sw_values)} sw values, "
              f"{args.n_draws} draws each, k={args.k}. Nothing written.")
        return

    rng = np.random.default_rng(args.seed)
    rows = []
    for fold in args.folds:
        for sw in args.sw_values:
            print(f"fold={fold} sw={sw:g} ...", flush=True)
            row = run_one(args.outputs_root, args.data_dir, fold, sw, rng,
                           n_draws=args.n_draws, k=args.k)
            if row is None:
                print(f"  SKIP fold={fold} sw={sw:g} (missing projections/splits)")
                continue
            rows.append(row)

    if not rows:
        sys.exit("ERROR: no (fold, sw) cell produced results -- check --outputs-root/--data-dir.")

    per_fold_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_path = args.out_dir / "overfit_diag_per_fold.csv"
    per_fold_df.to_csv(per_fold_path, index=False)
    print(f"Saved -> {per_fold_path}  ({len(per_fold_df)} rows)")

    value_cols = [c for c in per_fold_df.columns if c not in ("fold", "sw")]
    summary_df = (per_fold_df.groupby("sw")[value_cols]
                  .agg(["mean", "std"]))
    summary_df.columns = [f"{col}_{stat}" for col, stat in summary_df.columns]
    summary_df = summary_df.reset_index()
    summary_path = args.out_dir / "overfit_diag_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved -> {summary_path}")

    fig_path = args.out_dir / "overfit_diag.png"
    make_figure(per_fold_df, fig_path)
    print(f"Saved -> {fig_path}")


if __name__ == "__main__":
    main()
