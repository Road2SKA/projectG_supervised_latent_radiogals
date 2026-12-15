"""
score_nested_seed2.py — score the nested-CV BYOL hyperparameter sweep
(jobs/byol_hyperparameter_tuning/sbatch_hpsweep_nested_seed2.sh's 32-config
grid under outputs/hyperparameter_tuning_nested_seed2/, plus the reused
production sw=0 backbone for "pd128_qext_v1_wd1e-3_lrconst") against each
seed-2 outer fold's OWN validation split.

Per (config, fold): fits LogReg/RF/KNN (same settings as
run_hpsweep_classifiers.py: LogisticRegression(C=1.0), RandomForestClassifier
(n_estimators=200), KNeighborsClassifier(n_neighbors=15), all random_state/
seed=42) on train_sub_idx_f1, scores macro F1 (+ accuracy/recall_macro/
auc_macro) on val_idx_f1 — for BOTH encoder and projection embeddings.
Label set is "initial_pure", filtered exactly as scripts/train_head.py does
it: via suplat.data.label_sets.filter_dataset_rows(..., assert_filtered=
False), since train_sub_idx_f1.npy/val_idx_f1.npy (written by
scripts/make_val_split_cv.py) contain ALL labelled sources for f=1, not
pre-filtered to any label set.

Dataset-index -> embedding-row mapping is NEVER positional — only via each
fold's data/byol/train_index.npy, exactly as scripts/train_head.py does it
(see that script's module docstring "Index bookkeeping" section). val is
drawn from the SAME labelled_train_{encodings,projections}.npy array as
train_sub (both are subsets of the labelled-train pool for f=1) — there is
no separate "val embeddings" file.

Selection (per fold, across whichever configs are available): the metric is
LogReg's macro F1 on ENCODER embeddings only (not projection, not RF/KNN).
best_f1 = max over available configs; "tied" = every config within
TIE_TOLERANCE (0.01) of best_f1 — same rule and tolerance as
scripts/summarise_grid_seed1.py's select_for_group(). Exactly one tied
config is then picked as "selected" via TIE_BREAK_KEY below — this specific
tie-break (prefer smaller projection-dim as a fewest-trainable-params proxy,
then VICReg off, then higher weight decay, then a constant LR schedule,
then alphabetical run_name as a final deterministic fallback) was NOT
specified by the task; it mirrors the spirit/direction of
summarise_grid_seed1.py's own tie-break (fewest params, then the "simpler"
option, then higher wd) adapted to this grid's axes. Override
TIE_BREAK_KEY if a different priority is wanted — it is a pure function of
one config dict, with no other coupling.

test_idx.npy / test_index.npy / test_{encodings,projections}.npy are NEVER
read by this script (and must never be added) — this is a model-SELECTION
script; the held-out test fold stays completely unseen. See
tests/test_score_nested_seed2_no_test_idx.py (an AST check, not just a
runtime check) for what enforces this.

Outputs, under --out-dir (default outputs/grid_byol/selection/):
  scores_full.csv          long format: run_name,fold,embedding,classifier,
                            f1_macro,accuracy,auc_macro,recall_macro,
                            n_train_sub,n_val (one row per config x fold x
                            embedding x classifier that was actually scored)
  lr_encoder_f1_table.csv  the config x fold table the selection step reads:
                            rows=run_name, columns=fold_0..fold_4, values=
                            LogReg macro F1 on encoder embeddings
  selection_fold<i>.json   one per fold: best_f1, tied_configs, selected_config,
                            tie_break_rule, and production_* fields flagging
                            whether "pd128_qext_v1_wd1e-3_lrconst" is among
                            the best/tied/selected for that fold

Usage:
    python scripts/hyperparameter_sweep/score_nested_seed2.py
    python scripts/hyperparameter_sweep/score_nested_seed2.py --configs pd128_qext_v1_wd1e-3_lrconst --folds 0

Only configs/folds with a complete data/byol/ extraction (train_index.npy +
labelled_train_encodings.npy + labelled_train_projections.npy) are scored;
everything else is skipped with a printed warning, not a hard failure — most
of the 32-config grid has not finished training yet, so partial coverage is
expected (see each selection_fold<i>.json's n_configs_available).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, label_binarize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from suplat.data.label_sets import class_names_for, filter_dataset_rows, is_pure_label_set  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LABEL_SET = "initial_pure"
IS_PURE = is_pure_label_set(LABEL_SET)
CLASS_NAMES = class_names_for(LABEL_SET)
N_CLASSES = len(CLASS_NAMES)

FOLDS = [0, 1, 2, 3, 4]
F_LABEL_STR = "1"  # f_label=1.0, per train_sub_idx_f1.npy / val_idx_f1.npy

# Classifier settings, matching run_hpsweep_classifiers.py exactly.
CLF_SEED = 42
RF_N_ESTIMATORS = 200
KNN_N_NEIGHBORS = 15
LR_C = 1.0

PERSIST_DIR = Path("/capstor/store/cscs/ska/sk036/p3_SUPLAT")
REUSED_RUN_NAME = "pd128_qext_v1_wd1e-3_lrconst"

# The seeds every nested-CV sweep/final-backbone job in this chain trains
# with (--training-seed 2 --data-seed 2, transductive and inductive alike)
# -- single source of truth, so a --no-timestamp run dir's
# data_seed_<N>/training_seed_<N> segment is only ever spelled out once.
DATA_SEED = 2
TRAINING_SEED = 2

PROD_BACKBONE_DIR = (PERSIST_DIR / "outputs" / "byol_runs"
                      / "pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1"
                      / f"data_seed_{DATA_SEED}" / f"training_seed_{TRAINING_SEED}")

TIE_TOLERANCE = 0.01  # same rule/tolerance as summarise_grid_seed1.py's select_for_group()

# ── grid definition — same 32 configs as sbatch_hpsweep_nested_seed2.sh ────
PD_AXIS  = [(128, "pd128"), (512, "pd512")]
AUG_AXIS = [("quart_ext", "qext"), ("quart", "qsmp")]
VIC_AXIS = [(False, "v0"), (True, "v1")]
WD_AXIS  = [(0.0001, "wd1e-4"), (0.001, "wd1e-3")]
LR_AXIS  = [("constant", "lrconst"), ("step", "lrstep")]


def all_configs():
    """All 32 (run_name -> attrs) grid points, as a dict keyed by run_name."""
    configs = {}
    for pd_val, pd_tag in PD_AXIS:
        for aug_val, aug_tag in AUG_AXIS:
            for vic_val, vic_tag in VIC_AXIS:
                for wd_val, wd_tag in WD_AXIS:
                    for lr_val, lr_tag in LR_AXIS:
                        name = f"{pd_tag}_{aug_tag}_{vic_tag}_{wd_tag}_{lr_tag}"
                        configs[name] = dict(
                            run_name=name, pd=pd_val, aug=aug_val,
                            vic=vic_val, wd=wd_val, lr_schedule=lr_val,
                        )
    return configs


def tie_break_key(cfg):
    """See module docstring — not task-specified, documented default."""
    pd_rank = 0 if cfg["pd"] == 128 else 1
    vic_rank = 0 if not cfg["vic"] else 1
    wd_rank = -cfg["wd"]
    lr_rank = 0 if cfg["lr_schedule"] == "constant" else 1
    return (pd_rank, vic_rank, wd_rank, lr_rank, cfg["run_name"])


TIE_BREAK_RULE_DESC = (
    "prefer projection_dim=128, then VICReg off, then higher weight decay, "
    "then lr_schedule='constant', then alphabetical run_name"
)


def resolve_run_dir(run_name, runs_root, no_reuse=False):
    """Path to the run's training_seed_<N> dir, or None if not found.

    no_reuse=True disables the PROD_BACKBONE_DIR substitution for
    REUSED_RUN_NAME entirely -- every run_name (including REUSED_RUN_NAME)
    is then resolved purely from runs_root, by globbing for a trained
    checkpoint. Needed for an inductive sweep: PROD_BACKBONE_DIR is the
    transductive production backbone, fitted on the full train+test pool --
    never a valid substitute once a run_name must be resolved from a
    pool-excluded, --fold-restricted inductive grid instead."""
    if run_name == REUSED_RUN_NAME and not no_reuse:
        return PROD_BACKBONE_DIR if PROD_BACKBONE_DIR.is_dir() else None
    candidates = sorted(
        runs_root.glob(f"{run_name}_*"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    if candidates:
        return candidates[0]
    # --no-timestamp runs (e.g. an inductive sweep) have no trailing
    # "_<timestamp>" suffix to glob for -- the run dir is
    # runs_root/run_name/data_seed_<N>/training_seed_<N> directly (train_byol.py's
    # own --no-timestamp OUTPUT_DIR convention -- NOT runs_root/run_name,
    # which is missing the data_seed_<N>/training_seed_<N> nesting train_byol.py
    # always adds regardless of --no-timestamp; this previously made every
    # --no-timestamp config resolve to None here, silently [SKIP]ping an
    # entire inductive sweep -- see outputs/logs/inductive/04_stage3_bugfix.md).
    direct = runs_root / run_name / f"data_seed_{DATA_SEED}" / f"training_seed_{TRAINING_SEED}"
    return direct if direct.is_dir() else None


def _no_timestamp_candidate_path(run_name, runs_root):
    """The exact --no-timestamp path resolve_run_dir() checks, for [SKIP]
    messages -- so a missing run dir prints the real path that was missing
    instead of making the reader re-derive it."""
    return runs_root / run_name / f"data_seed_{DATA_SEED}" / f"training_seed_{TRAINING_SEED}"


def fold_is_ready(run_dir, fold):
    byol_dir = run_dir / f"cross_val_{fold}" / "data" / "byol"
    return all((byol_dir / name).exists() for name in (
        "train_index.npy", "labelled_train_encodings.npy", "labelled_train_projections.npy",
    ))


def load_fold_split(run_dir, fold, splits_root, labels_full, embedding_kind):
    """(X_train, y_train, X_val, y_val, n_train_sub, n_val) for one
    (run, fold, embedding_kind). embedding_kind: "encoder" or "projection".
    Mirrors train_head.py's dataset-index -> embedding-row bookkeeping
    exactly (see module docstring)."""
    byol_dir = run_dir / f"cross_val_{fold}" / "data" / "byol"
    feature_name = "encodings" if embedding_kind == "encoder" else "projections"
    embeddings = np.load(byol_dir / f"labelled_train_{feature_name}.npy").astype(np.float32)
    train_index = np.load(byol_dir / "train_index.npy")
    index_to_row = {int(idx): row for row, idx in enumerate(train_index)}

    def rows_for(dataset_idx):
        return np.array([index_to_row[int(i)] for i in dataset_idx], dtype=np.int64)

    splits_dir = splits_root / f"cross_val_{fold}"
    train_sub_idx_raw = np.load(splits_dir / f"train_sub_idx_f{F_LABEL_STR}.npy")
    val_idx_raw       = np.load(splits_dir / f"val_idx_f{F_LABEL_STR}.npy")

    # train_sub_idx_f1.npy/val_idx_f1.npy contain ALL labelled sources for
    # f=1, not pre-filtered to any label set -> assert_filtered=False,
    # exactly like train_head.py's --f-given path.
    train_sub_idx, y_train = filter_dataset_rows(
        labels_full, train_sub_idx_raw, LABEL_SET, IS_PURE, assert_filtered=False)
    val_idx, y_val = filter_dataset_rows(
        labels_full, val_idx_raw, LABEL_SET, IS_PURE, assert_filtered=False)

    X_train = embeddings[rows_for(train_sub_idx)]
    X_val   = embeddings[rows_for(val_idx)]
    return X_train, y_train, X_val, y_val, len(train_sub_idx_raw), len(val_idx_raw)


def fit_and_score(X_train, y_train, X_val, y_val):
    """LR/RF/KNN on standardized features -> {clf_name: metrics dict}."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    classifiers = {
        "lr":  LogisticRegression(C=LR_C, max_iter=1000, random_state=CLF_SEED),
        "rf":  RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=CLF_SEED, n_jobs=-1),
        "knn": KNeighborsClassifier(n_neighbors=KNN_N_NEIGHBORS, n_jobs=-1),
    }

    out = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_val_s)
        y_prob = clf.predict_proba(X_val_s)
        out[name] = _evaluate(y_val, y_pred, y_prob)
    return out


def _evaluate(y_true, y_pred, y_prob):
    y_true_bin = label_binarize(y_true, classes=list(range(N_CLASSES)))
    aucs = []
    for i in range(N_CLASSES):
        if len(np.unique(y_true_bin[:, i])) < 2:
            aucs.append(None)
        else:
            aucs.append(float(roc_auc_score(y_true_bin[:, i], y_prob[:, i])))
    valid_aucs = [a for a in aucs if a is not None]
    return {
        "f1_macro":     float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy":     float(accuracy_score(y_true, y_pred)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc_macro":    float(np.mean(valid_aucs)) if valid_aucs else None,
    }


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-root", type=Path, default=Path("outputs/grid_byol"))
    ap.add_argument("--splits-root", type=Path, default=Path("outputs/data_splits/2"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/preprocessed/lotss"))
    ap.add_argument("--out-dir", type=Path, default=None,
                     help="default: <sweep-root>/scoring")
    ap.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    ap.add_argument("--no-reuse", action="store_true", default=False,
                     help="Disable the PROD_BACKBONE_DIR substitution for "
                          f"{REUSED_RUN_NAME!r} entirely -- resolve every run_name, "
                          "including that one, purely from --sweep-root. Default off "
                          "(unchanged transductive behaviour). Required for an inductive "
                          "sweep: the production backbone was fitted on the full "
                          "transductive train+test pool, never a valid substitute here.")
    ap.add_argument("--configs", nargs="+", default=None,
                     help="restrict to these run_names (default: all 32)")
    ap.add_argument("--expect-configs", type=int, default=None,
                     help="Fail loudly (exit 1, after still writing whatever WAS scored) if, "
                          "for any one of --folds, fewer than this many configs ended up "
                          "scored (i.e. present in lr_encoder_f1_table.csv for that fold). "
                          "Default None: unchanged transductive behaviour (a partially-"
                          "scored sweep is expected mid-run, not an error) -- the inductive "
                          "sweep job passes --expect-configs 16 (all 16 v1 configs must "
                          "resolve) so a resolution bug silently producing a header-only "
                          "CSV fails the job instead of fold 0 quietly scoring 0 configs.")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or (args.sweep_root / "scoring")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = args.sweep_root / "byol_runs"

    configs = all_configs()
    if args.configs:
        unknown = set(args.configs) - set(configs)
        if unknown:
            sys.exit(f"ERROR: unknown --configs not in the 32-config grid: {sorted(unknown)}")
        configs = {name: configs[name] for name in args.configs}

    labels_full = np.load(args.data_dir / "labels_filtered.npy")

    full_rows = []  # one dict per (config, fold, embedding, classifier)
    lr_encoder_f1 = {}  # run_name -> {fold: f1_macro}

    for run_name, cfg in sorted(configs.items()):
        run_dir = resolve_run_dir(run_name, runs_root, no_reuse=args.no_reuse)
        if run_dir is None:
            glob_pattern = runs_root / f"{run_name}_*"
            no_ts_path = _no_timestamp_candidate_path(run_name, runs_root)
            print(f"[SKIP] {run_name}: no run directory found "
                  f"(checked glob {glob_pattern} and direct path {no_ts_path})")
            continue

        for fold in args.folds:
            if not fold_is_ready(run_dir, fold):
                byol_dir = run_dir / f"cross_val_{fold}" / "data" / "byol"
                print(f"[SKIP] {run_name} fold {fold}: data/byol/ extraction incomplete "
                      f"(checked {byol_dir})")
                continue

            for embedding_kind in ("encoder", "projection"):
                X_train, y_train, X_val, y_val, n_train_sub, n_val = load_fold_split(
                    run_dir, fold, args.splits_root, labels_full, embedding_kind)
                metrics = fit_and_score(X_train, y_train, X_val, y_val)

                for clf_name, m in metrics.items():
                    full_rows.append(dict(
                        run_name=run_name, fold=fold, embedding=embedding_kind,
                        classifier=clf_name, n_train_sub=n_train_sub, n_val=n_val, **m,
                    ))
                    if embedding_kind == "encoder" and clf_name == "lr":
                        lr_encoder_f1.setdefault(run_name, {})[fold] = m["f1_macro"]

            print(f"[OK] {run_name} fold {fold}: "
                  f"lr/encoder f1={lr_encoder_f1.get(run_name, {}).get(fold, float('nan')):.4f}")

    # ── scores_full.csv ──────────────────────────────────────────────────────
    full_csv_path = out_dir / "scores_full.csv"
    fieldnames = ["run_name", "fold", "embedding", "classifier", "n_train_sub",
                  "n_val", "f1_macro", "accuracy", "recall_macro", "auc_macro"]
    with open(full_csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(full_rows)
    print(f"\nWrote {full_csv_path} ({len(full_rows)} rows)")

    # ── lr_encoder_f1_table.csv (config x fold) ────────────────────────────
    table_csv_path = out_dir / "lr_encoder_f1_table.csv"
    with open(table_csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_name"] + [f"fold_{f}" for f in args.folds])
        for run_name in sorted(lr_encoder_f1):
            writer.writerow([run_name] + [lr_encoder_f1[run_name].get(f, "") for f in args.folds])
    print(f"Wrote {table_csv_path}")

    # ── selection_fold<i>.json ───────────────────────────────────────────────
    for fold in args.folds:
        available = {name: f1s[fold] for name, f1s in lr_encoder_f1.items() if fold in f1s}
        if not available:
            print(f"[WARN] fold {fold}: no configs available — skipping selection_fold{fold}.json")
            continue

        best_f1 = max(available.values())
        tied_names = [name for name, f1 in available.items() if best_f1 - f1 <= TIE_TOLERANCE]
        selected_name = min(tied_names, key=lambda n: tie_break_key(configs[n]))

        prod_available = REUSED_RUN_NAME in available
        selection = {
            "fold": fold,
            "metric": "lr_encoder_f1_macro",
            "n_configs_available": len(available),
            "n_configs_expected": len(configs),
            "missing_configs": sorted(set(configs) - set(available)),
            "best_f1": best_f1,
            "tie_tolerance": TIE_TOLERANCE,
            "tied_configs": sorted(tied_names),
            "selected_config": selected_name,
            "tie_break_rule": TIE_BREAK_RULE_DESC,
            "production_config": REUSED_RUN_NAME,
            "production_available": prod_available,
            "production_f1": available.get(REUSED_RUN_NAME),
            "production_is_best": prod_available and available[REUSED_RUN_NAME] == best_f1,
            "production_is_tied": prod_available and REUSED_RUN_NAME in tied_names,
            "production_is_selected": selected_name == REUSED_RUN_NAME,
        }
        sel_path = out_dir / f"selection_fold{fold}.json"
        with open(sel_path, "w") as fh:
            json.dump(selection, fh, indent=2)
        print(f"Wrote {sel_path}  (best={best_f1:.4f}  tied={len(tied_names)}  "
              f"selected={selected_name}  production_tied={selection['production_is_tied']})")

    # ── --expect-configs: fail loudly instead of silently on a resolution
    #    bug that leaves every config [SKIP]ped (outputs/logs/inductive/
    #    04_stage3_bugfix.md) -- everything above has ALREADY been written
    #    (whatever partial/empty result that is), so this is reported, not
    #    hidden, either way; --expect-configs only decides the exit code. ──
    if args.expect_configs is not None:
        shortfalls = []
        for fold in args.folds:
            n_scored = sum(1 for f1s in lr_encoder_f1.values() if fold in f1s)
            if n_scored < args.expect_configs:
                shortfalls.append((fold, n_scored))
        if shortfalls:
            for fold, n_scored in shortfalls:
                print(f"ERROR: fold {fold}: only {n_scored}/{args.expect_configs} "
                      f"expected configs were scored.", file=sys.stderr)
            sys.exit(f"ERROR: --expect-configs {args.expect_configs} not met for "
                      f"{len(shortfalls)} fold(s) -- see [SKIP] lines above for why each "
                      "missing config's run directory/extraction wasn't found.")


if __name__ == "__main__":
    main()
