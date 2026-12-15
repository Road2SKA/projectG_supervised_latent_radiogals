"""
select_v1_nested_seed2.py — re-run model selection for the nested-CV BYOL
sweep (score_nested_seed2.py), restricted to the 16 VICReg-ON ("v1") configs
only.

Why: the sw>0 final-backbone runs showed VICReg-off backbones collapse
under supervision, while the VICReg-on production backbone never collapses
(see claude/handover-nested-cv.md, item 6). VICReg is therefore fixed ON as
a design choice. This script re-derives, for each fold, which of the 16 v1
configs would have been selected if the original sweep had only ever
considered v1 configs — same metric/rule as score_nested_seed2.py (LogReg
macro F1 on encoder embeddings, 0.01 tie tolerance, same tie-break minus the
now-constant VICReg-off/on level) — WITHOUT recomputing any classifier fits:
the per-config-per-fold F1 values already exist in score_nested_seed2.py's
lr_encoder_f1_table.csv (all 32 configs x 5 folds, already fully scored),
so this script only re-does the selection arithmetic over that table.

Never touches score_nested_seed2.py's own outputs (scores_full.csv,
lr_encoder_f1_table.csv, selection_fold<i>.json) — writes a new, separate
selection_v1_fold<i>.json per fold, next to the old files.

Usage:
    python scripts/hyperparameter_sweep/select_v1_nested_seed2.py
    python scripts/hyperparameter_sweep/select_v1_nested_seed2.py \\
        --scoring-dir outputs/grid_byol/selection
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_nested_seed2 import TIE_TOLERANCE, REUSED_RUN_NAME, all_configs  # noqa: E402

TIE_BREAK_RULE_DESC_V1 = (
    "v1-restricted: prefer projection_dim=128, then higher weight decay, "
    "then lr_schedule='constant', then alphabetical run_name "
    "(VICReg level dropped from score_nested_seed2.py's tie-break since "
    "every candidate here is already VICReg-on)"
)


def tie_break_key_v1(cfg):
    """Same as score_nested_seed2.tie_break_key() minus the vic_rank term."""
    pd_rank = 0 if cfg["pd"] == 128 else 1
    wd_rank = -cfg["wd"]
    lr_rank = 0 if cfg["lr_schedule"] == "constant" else 1
    return (pd_rank, wd_rank, lr_rank, cfg["run_name"])


def load_table(scoring_dir):
    """run_name -> {fold: f1}, from score_nested_seed2.py's lr_encoder_f1_table.csv."""
    path = scoring_dir / "lr_encoder_f1_table.csv"
    rows = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fold_cols = [c for c in reader.fieldnames if c.startswith("fold_")]
        for row in reader:
            run_name = row["run_name"]
            rows[run_name] = {}
            for c in fold_cols:
                fold = int(c.split("_")[1])
                v = row[c]
                if v not in ("", None):
                    rows[run_name][fold] = float(v)
    folds = sorted(int(c.split("_")[1]) for c in fold_cols)
    return rows, folds


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scoring-dir", type=Path,
                     default=Path("outputs/grid_byol/selection"))
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                     help="default: every fold present in lr_encoder_f1_table.csv")
    return ap.parse_args()


def main():
    args = parse_args()
    scoring_dir = args.scoring_dir

    configs = all_configs()
    v1_configs = {name: cfg for name, cfg in configs.items() if cfg["vic"]}
    assert len(v1_configs) == 16, f"expected 16 v1 configs, got {len(v1_configs)}"

    table, folds = load_table(scoring_dir)
    if args.folds is not None:
        folds = args.folds

    failed_folds = []
    for fold in folds:
        available = {name: f1s[fold] for name, f1s in table.items()
                     if name in v1_configs and fold in f1s}
        if not available:
            print(f"[WARN] fold {fold}: no v1 configs available — skipping selection_v1_fold{fold}.json "
                  f"(lr_encoder_f1_table.csv has no fold_{fold} entry for any of the 16 v1 configs -- "
                  "check score_nested_seed2.py's own [SKIP] output for why)")
            failed_folds.append(fold)
            continue

        best_f1 = max(available.values())
        tied_names = [name for name, f1 in available.items() if best_f1 - f1 <= TIE_TOLERANCE]
        selected_name = min(tied_names, key=lambda n: tie_break_key_v1(v1_configs[n]))

        prod_available = REUSED_RUN_NAME in available
        selection = {
            "fold": fold,
            "metric": "lr_encoder_f1_macro",
            "restricted_to": "vicreg_on_v1_configs",
            "n_configs_available": len(available),
            "n_configs_expected": len(v1_configs),
            "missing_configs": sorted(set(v1_configs) - set(available)),
            "best_f1": best_f1,
            "tie_tolerance": TIE_TOLERANCE,
            "tied_configs": sorted(tied_names),
            "selected_config": selected_name,
            "tie_break_rule": TIE_BREAK_RULE_DESC_V1,
            "production_config": REUSED_RUN_NAME,
            "production_available": prod_available,
            "production_f1": available.get(REUSED_RUN_NAME),
            "production_is_best": prod_available and available[REUSED_RUN_NAME] == best_f1,
            "production_is_tied": prod_available and REUSED_RUN_NAME in tied_names,
            "production_is_selected": selected_name == REUSED_RUN_NAME,
        }
        sel_path = scoring_dir / f"selection_v1_fold{fold}.json"
        with open(sel_path, "w") as fh:
            json.dump(selection, fh, indent=2)
        print(f"Wrote {sel_path}  (best={best_f1:.4f}  tied={len(tied_names)}  "
              f"selected={selected_name}  production_tied={selection['production_is_tied']}  "
              f"production_selected={selection['production_is_selected']})")

    # ── fail loudly instead of silently (outputs/logs/inductive/
    #    04_stage3_bugfix.md) -- a requested fold with no selection file
    #    written must not exit 0; downstream stages (5, 8) need
    #    selection_v1_fold<i>.json to exist and will fail confusingly on a
    #    missing-file error otherwise, with no indication the REAL failure
    #    happened here. ─────────────────────────────────────────────────────
    if failed_folds:
        sys.exit(f"ERROR: {len(failed_folds)} requested fold(s) got no selection_v1_fold<i>.json: "
                  f"{failed_folds} -- see [WARN] lines above.")


if __name__ == "__main__":
    main()
