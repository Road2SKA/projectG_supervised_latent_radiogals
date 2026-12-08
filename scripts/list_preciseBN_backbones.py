"""
list_preciseBN_backbones.py — enumerates the 95 backbones the precise-BN
recalibration pass covers, shared by
jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh (which
indexes into this list by SLURM_ARRAY_TASK_ID) and tests/.

  65 _labelfix backbones  -- the sw>0/fraction production backbones
                             (jobs/.../sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh's
                             own 13 (sw,f) pairs x 5 folds).
  25 sw=0.0 backbones     -- outputs/byol_runs_nested_v1/'s 5 f-values x 5 folds
                             (never _labelfix -- sw=0 training is label-
                             independent, so the contamination fix never
                             applied to it; recalibrated anyway here since
                             each is still its own independently-trained
                             checkpoint with its own BN state).
   5 tuning-view backbones -- the ones outputs/grids_nested_seed2/heads_v1
                             (the TUNING grid) and
                             scripts/hyperparameter_sweep/select_v1_nested_seed2.py
                             actually used: one per fold, resolved the
                             SAME way jobs/sbatch_grid_heads_nested_seed2_v1.sh
                             resolves its own backbone (PROD_BACKBONE_DIR
                             special-case for the lrconst config, sweep-
                             tree glob otherwise).

Each entry also carries needs_aug: for the 90 production backbones, True
iff some selected head group at that EXACT (fold, sw, f) actually reads
--aug quart_ext_nonoise (outputs/grids_nested_seed2/selection_<group>_fold<i>.json
-> heads_v1/<name>/fold_<i>/config.json); for the 5 tuning-view backbones,
always True -- the heads_v1 TUNING grid sweeps aug in {off, quart_ext_nonoise}
unconditionally on every fold (jobs/sbatch_grid_heads_nested_seed2_v1.sh's
own AUGS=("off" "quart_ext_nonoise")), not just on whichever cell a later
selection happened to pick.

Usage:
    python scripts/list_preciseBN_backbones.py                 # print all, tab-separated
    python scripts/list_preciseBN_backbones.py --index 42       # print just row 42
    python scripts/list_preciseBN_backbones.py --count          # print 95 and exit
    python scripts/list_preciseBN_backbones.py --indices independent   # comma-joined, for --array=
    python scripts/list_preciseBN_backbones.py --indices dependent    # ditto, the 20 sw0/f<1 entries
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

CONFIGS_BY_FOLD = {
    0: "pd128_qext_v1_wd1e-3_lrstep", 1: "pd128_qext_v1_wd1e-3_lrconst",
    2: "pd128_qext_v1_wd1e-3_lrconst", 3: "pd128_qext_v1_wd1e-3_lrstep",
    4: "pd128_qext_v1_wd1e-3_lrconst",
}
HEAD_GROUPS = ["Linear_encoder", "Linear_projection", "MLP1_encoder",
               "MLP1_projection", "MLP2_encoder", "MLP2_projection"]
SW_F_LABELFIX = ([(sw, f) for sw in ("0.05", "0.1") for f in ("0.05", "0.1", "0.25", "0.5", "1")]
                 + [(sw, "1") for sw in ("0.5", "1", "10")])
SW_F_SW0 = [("0.0", f) for f in ("0.05", "0.1", "0.25", "0.5", "1")]
TASK_SW_F = (  # the 33 (task,sw,f) production cells, for aug-need lookup
    [("wsup", sw, "1") for sw in ("0.0", "0.05", "0.1", "0.5", "1.0", "10.0")]
    + [("fractions", sw, f) for sw in ("0.0", "0.05", "0.1") for f in ("0.05", "0.1", "0.25", "0.5", "1")]
    + [("fri_vs_frii", sw, "1") for sw in ("0.0", "0.05", "0.1", "0.5", "1.0", "10.0")]
    + [("multilabel", sw, "1") for sw in ("0.0", "0.05", "0.1", "0.5", "1.0", "10.0")]
)
_SW_DISPLAY = {"0.5": "0.5", "1": "1.0", "10": "10.0"}  # labelfix-grid sw-tag -> production sw-tag
FOLDS = range(5)  # the 5 real outer folds -- a module constant (not a magic 5) so tests can shrink it


def _production_aug_needed_set(persist_dir):
    """{(fold, sw, f)} over the 33 (task,sw,f) cells where some selected
    head group at that fold reads --aug quart_ext_nonoise. sw/f here match
    the PRODUCTION cell's own string form (e.g. "0.0", "1.0"), not the
    labelfix-grid's ("0.5", "1")."""
    grids_dir = persist_dir / "outputs" / "grids_nested_seed2"
    heads_grid_dir = grids_dir / "heads_v1"
    needed = set()
    for fold in FOLDS:
        for group in HEAD_GROUPS:
            with open(grids_dir / f"selection_{group}_fold{fold}.json") as fh:
                name = json.load(fh)["selected_config"]
            with open(heads_grid_dir / name / f"fold_{fold}" / "config.json") as fh:
                cfg = json.load(fh)
            if cfg["aug"] != "quart_ext_nonoise":
                continue
            for _task, sw, f in TASK_SW_F:
                needed.add((fold, sw, f))
    return needed


def _tuning_view_run_dir(persist_dir, fold):
    """Mirrors jobs/sbatch_grid_heads_nested_seed2_v1.sh's own backbone
    resolution exactly (PROD_BACKBONE_DIR special-case for lrconst, sweep-
    tree glob for lrstep)."""
    scoring_dir = persist_dir / "outputs" / "hyperparameter_tuning_nested_seed2" / "scoring"
    with open(scoring_dir / f"selection_v1_fold{fold}.json") as fh:
        selected = json.load(fh)["selected_config"]
    prod_run_name = "pd128_qext_v1_wd1e-3_lrconst"
    if selected == prod_run_name:
        return persist_dir / "outputs" / "byol_runs" / f"{prod_run_name}_sw0.0_f1" / "data_seed_2" / "training_seed_2"
    sweep_root = persist_dir / "outputs" / "hyperparameter_tuning_nested_seed2" / "byol_runs"
    candidates = sorted(sweep_root.glob(f"{selected}_*"),
                         key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"no sweep run dir matching {sweep_root}/{selected}_* for fold {fold}")
    return candidates[0]


def list_backbones(persist_dir):
    """Returns the 95-entry list, in a fixed, deterministic order:
    [(key, run_dir, fold, f_label, needs_aug), ...]. run_dir is a Path to
    the training_seed_N-equivalent dir (NOT including cross_val_<fold>)."
    """
    persist_dir = Path(persist_dir)
    nested_v1_root = persist_dir / "outputs" / "byol_runs_nested_v1" / "byol_runs"
    aug_needed = _production_aug_needed_set(persist_dir)

    backbones = []
    for fold in FOLDS:
        cfg = CONFIGS_BY_FOLD[fold]
        for sw, f in SW_F_LABELFIX:
            run_dir = nested_v1_root / f"{cfg}_sw{sw}_f{f}_labelfix" / "data_seed_2" / "training_seed_2"
            prod_sw = _SW_DISPLAY.get(sw, sw)
            needs_aug = (fold, prod_sw, f) in aug_needed
            backbones.append((f"labelfix_fold{fold}_sw{sw}_f{f}", run_dir, fold, f, needs_aug))
        for sw, f in SW_F_SW0:
            run_dir = nested_v1_root / f"{cfg}_sw{sw}_f{f}" / "data_seed_2" / "training_seed_2"
            needs_aug = (fold, sw, f) in aug_needed
            backbones.append((f"sw0_fold{fold}_f{f}", run_dir, fold, f, needs_aug))

    for fold in FOLDS:
        run_dir = _tuning_view_run_dir(persist_dir, fold)
        backbones.append((f"tuningview_fold{fold}", run_dir, fold, "1", True))

    # 65 _labelfix + 25 sw0 + 5 tuning-view at the real FOLDS=range(5)/
    # SW_F_LABELFIX(13)/SW_F_SW0(5) grid; computed from the module
    # constants (not hardcoded) so a test can shrink them and still get a
    # meaningful self-check.
    expected = len(FOLDS) * (len(SW_F_LABELFIX) + len(SW_F_SW0)) + len(FOLDS)
    assert len(backbones) == expected, f"expected {expected} backbones, got {len(backbones)}"
    return backbones


_DEPENDENT_SECONDARY_RE = re.compile(r"^sw0_fold\d+_f(.+)$")


def is_dependent_secondary(key):
    """True iff `key` is one of the 20 sw0/f<1 "secondary" entries whose
    recalibration depends on that SAME fold's sw0/f1 "primary" entry having
    already been recalibrated (see
    jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh's
    IS_SECONDARY_SW0 branch -- sw=0 training is f-independent, so
    sw0_fold<i>_f<f> for f!=1 has no byol_model_best.pt of its own and
    reuses that fold's sw0_fold<i>_f1 checkpoint). Every other key (the 65
    _labelfix entries, the 5 sw0_fold<i>_f1 entries, and the 5 tuningview
    entries) is "independent": its own recalibration never waits on any
    other array task, so all 75 can run in a single array with no ordering
    requirement."""
    m = _DEPENDENT_SECONDARY_RE.match(key)
    return m is not None and m.group(1) != "1"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persist-dir", type=Path, default=None,
                     help="Default: $PERSIST_DIR environment variable.")
    ap.add_argument("--index", type=int, default=None,
                     help="Print only this row (0-based) -- for SLURM_ARRAY_TASK_ID indexing.")
    ap.add_argument("--count", action="store_true", help="Print the total count and exit.")
    ap.add_argument("--indices", choices=["all", "independent", "dependent"], default=None,
                     help="Print a single comma-joined 0-based index list (directly usable "
                          "as sbatch --array=<...>) instead of the tab-separated rows. "
                          "'independent' = the 75 entries with no intra-array ordering "
                          "requirement (65 _labelfix + 5 sw0/f1 + 5 tuningview) -- safe to "
                          "submit as one array with zero expected failures. 'dependent' = "
                          "the 20 sw0/f<1 entries that each need their OWN fold's sw0/f1 "
                          "entry (part of 'independent') recalibrated first -- submit this "
                          "array with --dependency=afterok:<independent job id> so it only "
                          "starts once every 'independent' task has actually succeeded. "
                          "'all' = every index, unfiltered.")
    args = ap.parse_args()

    persist_dir = args.persist_dir or os.environ.get("PERSIST_DIR")
    if not persist_dir:
        sys.exit("ERROR: --persist-dir not given and PERSIST_DIR not set.")
    backbones = list_backbones(Path(persist_dir))

    if args.count:
        print(len(backbones))
        return

    if args.indices is not None:
        if args.indices == "all":
            idxs = range(len(backbones))
        elif args.indices == "independent":
            idxs = [i for i, b in enumerate(backbones) if not is_dependent_secondary(b[0])]
        else:
            idxs = [i for i, b in enumerate(backbones) if is_dependent_secondary(b[0])]
        print(",".join(str(i) for i in idxs))
        return

    rows = [backbones[args.index]] if args.index is not None else backbones
    for key, run_dir, fold, f, needs_aug in rows:
        print(f"{key}\t{run_dir}\t{fold}\t{f}\t{int(needs_aug)}")


if __name__ == "__main__":
    main()
