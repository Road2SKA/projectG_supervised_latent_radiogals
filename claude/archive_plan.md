Outputs/ reorg plan (nested-CV seed-2 pipeline) — EXECUTED 2026-12-08
====================================================================

Status: DONE. All phases below executed as approved, with 3 deviations
from the literal text (all per explicit user decisions on the open
questions): (1) outputs/byol_runs/ wholesale archive deferred, only the
scoped copy (fold 1/2/4 into grid_byol/tuningview/) done; (2) Supervised's
7 selection files moved into grid_classifiers/selection/ rather than
archived; (3) no inner-path alias scaffolding for the heads_v1_pbn->heads
/ knn_rf_v1_pbn->knn_rf renames -- top-level symlinks only. Also handled
during execution, not in the original plan text: relocated
hyperparameter_tuning_nested_seed2/figures_umap.tar and the lrstep
config's own small run-level metadata files (status.json, cv_summary.json,
logs/*) into _archive/grid_byol_sweep_other_configs/ and
grid_byol/selection/pd128_qext_v1_wd1e-3_lrstep_run_meta/ respectively
(not called out explicitly below, discovered mid-execution); fixed 5
pre-existing tests whose DRY_RUN/real-data checks broke because they
exercised now-dead/superseded pathways (the original all-32-config heads
grid, the non-pbn production scripts, list_preciseBN_backbones.py's real-
tree CLI check) -- see tests/test_grid_heads_nested_seed2_dry_run.py,
tests/test_grid_heads_nested_seed2_v1_dry_run.py (this one needed a REAL
fix, not a skip -- it tests the LIVE v1 script whose backbone-resolution
logic this reorg legitimately changed),
tests/test_list_preciseBN_backbones.py,
tests/test_production_nested_seed2_v1_split_and_test_access.py. Final
state: 342 passed, 50 skipped (same 2 pre-existing unrelated failures as
always, ignored); new test tests/test_nested_reorg_paths_resolve.py (25
tests) added. Phase 7 verification: check_nested_production.py --check
all byte-identical to the pre-reorg baseline; summarise_production_seed2.py
--layout nested's long/means/paired/input_comparison.csv all byte-identical
(md5-equivalent) to the pre-reorg baseline. Before/after counts in
"Final report" at the end of this file.

Below is the plan as originally written and approved, kept for the
record.

---

Status (ORIGINAL, pre-execution): DRAFT. No files moved/copied/deleted/symlinked yet. This document
is the thing to review; nothing executes until you say go. Precondition
confirmed before writing this: no jobs running (per your message), and no
file currently in any of the trees below is being written by anything.

Scope confirmed from `claude/handover-nested-cv.md` + CLAUDE.md + two
read-only inventory/dependency-map passes over the actual disk + repo
(nothing moved during that research either).


OPEN DECISIONS — please resolve before I execute
---------------------------------------------------

**1. `outputs/byol_runs/` wholesale archive — recommend NOT doing this now.**
Your spec says: "Archive to _archive/ (one tar each): ... outputs/byol_runs
whole (after the copy above is verified, then remove the scratch symlink)."

I checked what actually reads `outputs/byol_runs/` (it's a symlink to
`/capstor/scratch/cscs/mbredber/p3_SUPLAT/byol_runs/`, 23 run-name dirs,
15508 files, 23 configs — NOT just the one tuning-view backbone). Besides
the nested-CV pipeline, it is the **live backbone store for `cv5`,
`seed1`, `seed1_v2` pipelines and `notebooks/classification_v2.ipynb`**,
which literally globs and opens checkpoints under it at execution time
(`RUN_GLOB_BASE = f"byol_runs/{_glob_name}"`, direct `byol_model_best.pt`
loads). ~15 non-nested scripts and 40+ non-nested job scripts also
hardcode it as their backbone root.

Archiving it wholesale and removing the symlink would break all of that —
directly contradicting your adjacent instruction to leave
`production_seed2_v2`, `grids_seed1_v2`, and `notebook_v2` untouched (they
depend on exactly this tree). I think the "whole" instruction was written
assuming `byol_runs/` was nested-CV-scoped the way `byol_runs_nested_v1/`
is; it isn't.

**Recommendation**: do the explicitly-scoped COPY (cross_val_1/2/4 of the
production config into `grid_byol/tuningview/`, step 1.4 below) now, since
that's independent and safe, but **defer** the wholesale archive of
`outputs/byol_runs/` until `production_seed2_v2`/`grids_seed1_v2`/
`notebook_v2` are themselves retired — consistent with the deferral you
already stated for those three. If you want it archived anyway this
pass, say so explicitly and I'll proceed, but `classification_v2.ipynb`
and the `cv5`/`seed1`/`seed1_v2` jobs will stop working until someone
extracts the tar back out.

**2. Supervised's selection files have no pbn counterpart — recommend
carving them into `grid_classifiers/selection/` rather than archiving.**
Supervised was excluded from pbn re-selection (it doesn't read BYOL
embeddings, so precise-BN recalibration can't change it) — its selection
lives ONLY as 7 loose top-level files in `grids_nested_seed2/`
(`selection_Supervised_fold{0-4}.json`, `Supervised_fold_table.csv`,
`table_Supervised.tex`), never duplicated into `grids_nested_seed2_pbn/`.
Your spec's archive bullet ("`grids_nested_seed2/{heads,heads_v1,knn_rf_v1}`
plus its top-level non-pbn selection JSONs and fold tables") literally
includes these 7 files — but `grid_classifiers/supervised/` (the grid
itself) stays live under your plan, so archiving its only selection
record would leave that live grid without an accompanying selection in
the new tree (recoverable only by extracting the tar). I've planned to
move these 7 files into `grid_classifiers/selection/` alongside the 70
pbn ones instead. Flag if you'd rather follow the literal instruction.

**3. Symlink fidelity for the two moved tuning-view backbones (fold 0/3
lrstep).** Moving `cross_val_0`/`cross_val_3` out of their original
relative position (`hyperparameter_tuning_nested_seed2/byol_runs/
pd128_qext_v1_wd1e-3_lrstep_20261205_0949/data_seed_2/training_seed_2/
cross_val_{0,3}`) into `grid_byol/tuningview/fold{0,3}/` means a plain
top-level symlink (`hyperparameter_tuning_nested_seed2 -> grid_byol`)
won't make that exact old sub-path resolve, since `grid_byol/` doesn't
mirror the old internal shape. I checked whether anything actually
dereferences `run_dir` as a live path post-hoc: `check_nested_production.py`
and `summarise_production_seed2.py` both only parse the backbone NAME out
of the `run_dir` string (`Path(run_dir).parent.parent.parent.name`) — they
never `.open()`/`.is_file()` it. So nothing currently breaks either way.
**Plan below uses the simple top-level symlink only** (satisfies the
letter of "leave a symlink at every old top-level name"); I can add a
small inner alias scaffold for full old-path fidelity if you want
belt-and-suspenders (cheap, ~4 extra symlinks) — say so and I'll add it.


Current top-level `outputs/` contents (confirmed, 2026-12-08)
-----------------------------------------------------------------
`_archive/`, `byol_runs` (symlink -> scratch), `byol_runs_nested_v1/`,
`data_splits/`, `grids_nested_seed2/`, `grids_nested_seed2_pbn/`,
`grids_seed1_v2/` (untouched), `hyperparameter_tuning_nested_seed2/`,
`logs/`, `notebook_v2/` (untouched), `production_nested_seed2_pbn/`,
`production_seed2_v2/` (untouched). (`grids_seed1`, `grids_seed1_test`,
`production_seed2` etc. are already archived from the 2026-12-06 Quota
Cleanup — not present at top level.)

Baseline counts (captured now, for the before/after report and to diff
against post-move audit reruns):
- Project (store) file count: 39638
- `byol_runs` (scratch) file count: 15508
- Group quota (`lfs quota -g sk036`): 42306 files / 143.3M kbytes (≈137GB)
  — shared across p1/p2/p3/p4 under sk036, not p3_SUPLAT-exclusive.
- Per-tree (store): `hyperparameter_tuning_nested_seed2/` 99 files/24G;
  `byol_runs_nested_v1/` 3209/36G; `grids_nested_seed2/` (heads 0,
  heads_v1 8639/99M, heads_v1_pbn 4320/28M, knn_rf_v1 480/8.9M,
  knn_rf_v1_pbn 480/8.9M, supervised 1440/17M, +77 loose files);
  `grids_nested_seed2_pbn/` 70 files/388K;
  `production_nested_seed2_pbn/` 7483 files/1.5G.


Target layout
-------------
```
outputs/
  grid_byol/
    tuningview/{fold0,fold1,fold2,fold3,fold4}/   5 tuning-view backbones
    selection/                                     BYOL sweep scoring+selection
  grid_classifiers/
    heads/            (<- heads_v1_pbn)
    knn_rf/           (<- knn_rf_v1_pbn)
    supervised/       (unchanged, just relocated)
    selection/         (<- grids_nested_seed2_pbn + Supervised's 7 carve-out files)
  final_byol/          (<- byol_runs_nested_v1, straight rename)
  final_classifiers/   (<- production_nested_seed2_pbn, straight rename)
  data_splits/   (unchanged)
  logs/          (unchanged)
  _archive/      (unchanged, gains new entries)
  byol_runs                          -> symlink, UNCHANGED this pass (see Decision 1)
  hyperparameter_tuning_nested_seed2 -> symlink to grid_byol
  grids_nested_seed2                 -> symlink to grid_classifiers (+ 2 inner aliases)
  grids_nested_seed2_pbn             -> symlink to grid_classifiers/selection
  byol_runs_nested_v1                -> symlink to final_byol
  production_nested_seed2_pbn        -> symlink to final_classifiers
  grids_seed1_v2/, production_seed2_v2/, notebook_v2/   untouched
```


Phase 0 — baseline capture (before anything moves)
---------------------------------------------------
1. Save current `check_nested_production.py --check all` and
   `summarise_production_seed2.py --layout nested` output against
   `outputs/production_nested_seed2_pbn` (current name) to
   `/tmp/.../scratchpad/baseline_check.log` / `baseline_summary/` — this
   is the reference Phase 7 diffs against after the rename.
2. Snapshot `find <tree> | wc -l` for every tree below (already captured
   above; re-verify immediately before moving in case anything changed).


Phase 1 — `grid_byol/`
------------------------
1.1. `mkdir -p outputs/grid_byol/tuningview`
1.2. MOVE (same filesystem, atomic): fold 0/3 lrstep runs —
   `mv outputs/hyperparameter_tuning_nested_seed2/byol_runs/pd128_qext_v1_wd1e-3_lrstep_20261205_0949/data_seed_2/training_seed_2/cross_val_0 outputs/grid_byol/tuningview/fold0`
   `mv .../cross_val_3 outputs/grid_byol/tuningview/fold3`
1.3. Verify: `find outputs/grid_byol/tuningview/fold{0,3} | wc -l` == 25+25
   (matches the live source count already confirmed).
1.4. COPY (cross-filesystem, scratch -> store): fold 1/2/4 production
   backbone, SCOPED to checkpoints + byol/ + byol_preciseBN/ arrays only
   (explicitly excluding `data/classifiers/`, `data/downstream_classifiers/`,
   `data/umap/*.parquet`, `figures/` — present in the source 203-file/fold
   dir but out of scope per your parenthetical). I'm also copying
   `config.json` and `projection_metrics.json` (tiny, not literally
   "checkpoints"/"arrays" but needed for any future provenance read) —
   flag if you'd rather exclude those too.
   For N in {1,2,4}:
   ```
   SRC=outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2/cross_val_$N
   DST=outputs/grid_byol/tuningview/fold$N
   mkdir -p $DST/data/byol $DST/data/byol_preciseBN
   cp $SRC/byol_model_best.pt $SRC/byol_model_best_preciseBN.pt $SRC/config.json $SRC/projection_metrics.json $DST/
   cp $SRC/data/byol/*.npy $DST/data/byol/
   cp $SRC/data/byol_preciseBN/*.npy $DST/data/byol_preciseBN/
   ```
1.5. Verify: file count in each `$DST` == count of files actually copied
   (explicit list, not a wildcard count against the ORIGINAL 203-file dir,
   since we're deliberately copying a subset).
1.6. MOVE selection/scoring output: `mv outputs/hyperparameter_tuning_nested_seed2/scoring outputs/grid_byol/selection`
1.7. Relocate ALREADY-EXISTING tars (no new tar needed — these were
   created in the 2026-12-06 Quota Cleanup, just need relocating):
   ```
   mkdir -p outputs/_archive/grid_byol_sweep_other_configs
   mv outputs/hyperparameter_tuning_nested_seed2/byol_runs/*.tar outputs/_archive/grid_byol_sweep_other_configs/
   mv outputs/hyperparameter_tuning_nested_seed2/byol_runs/pd128_qext_v1_wd1e-3_lrstep_20261205_0949/data_seed_2/training_seed_2/unused_folds.tar \
      outputs/_archive/grid_byol_sweep_other_configs/pd128_qext_v1_wd1e-3_lrstep_20261205_0949_unused_folds.tar
   ```
   Verify: `tar -tf` entry count for each relocated tar is unchanged
   (trivial — content untouched, only path changed).
1.8. Remove now-empty scaffold: `hyperparameter_tuning_nested_seed2/`'s
   empty `data/`, `figures/`, `logs/` dirs, and the now-empty
   `byol_runs/pd128_..._lrstep.../data_seed_2/training_seed_2/` ->
   `data_seed_2/` -> `pd128_..._lrstep.../` -> `byol_runs/` chain, then the
   tree root itself — `rmdir` only (never `rm -rf`), so this fails loudly
   if anything unexpected is still inside.
1.9. Symlink: `ln -s grid_byol outputs/hyperparameter_tuning_nested_seed2`


Phase 2 — `grid_classifiers/`
-------------------------------
2.1. `mkdir -p outputs/grid_classifiers`
2.2. MOVE: `mv outputs/grids_nested_seed2/heads_v1_pbn outputs/grid_classifiers/heads`
2.3. MOVE: `mv outputs/grids_nested_seed2/knn_rf_v1_pbn outputs/grid_classifiers/knn_rf`
2.4. MOVE: `mv outputs/grids_nested_seed2/supervised outputs/grid_classifiers/supervised`
2.5. MOVE: `mv outputs/grids_nested_seed2_pbn outputs/grid_classifiers/selection`
2.6. MOVE (Decision 2's carve-out): `mv outputs/grids_nested_seed2/selection_Supervised_fold*.json outputs/grids_nested_seed2/Supervised_fold_table.csv outputs/grids_nested_seed2/table_Supervised.tex outputs/grid_classifiers/selection/`
2.7. Verify counts: `grid_classifiers/heads` == 4320, `knn_rf` == 480,
   `supervised` == 1440, `selection` == 70 (pbn) + 7 (Supervised carve-out)
   = 77.
2.8. Remove dead empty dir: `rmdir outputs/grids_nested_seed2/heads`
   (confirmed 0 files, never-finished unrestricted grid — nothing to
   archive).
2.9. Archive (NEW tar needed — these are genuinely superseded, not
   already packed): `grids_nested_seed2/heads_v1`, `knn_rf_v1`, and the
   remaining 70 loose non-Supervised selection/table files.
   ```
   cd outputs/grids_nested_seed2
   tar -cf heads_v1.tar heads_v1/
   tar -cf knn_rf_v1.tar knn_rf_v1/
   tar -cf non_pbn_selection_tables.tar selection_*.json *_fold_table.csv table_*.tex   # the remaining 70, Supervised's 7 already moved out in 2.6
   ```
   Verify-then-remove, per file-count comparison, for each:
   `find heads_v1/ | wc -l` vs `tar -tf heads_v1.tar | wc -l`, etc.
   Only `rm -rf heads_v1/` (and the loose files) once counts match.
   `mv *.tar outputs/_archive/grid_classifiers_pre_pbn/` (new subfolder).
2.10. Remove now-empty `grids_nested_seed2/` directory.
2.11. Symlinks:
   `ln -s grid_classifiers outputs/grids_nested_seed2`
   `ln -s grid_classifiers/selection outputs/grids_nested_seed2_pbn`
   Inner aliases (needed because of the heads_v1_pbn->heads /
   knn_rf_v1_pbn->knn_rf rename, so the FIRST symlink's old sub-paths
   actually resolve):
   `ln -s heads outputs/grid_classifiers/heads_v1_pbn`
   `ln -s knn_rf outputs/grid_classifiers/knn_rf_v1_pbn`


Phase 3 — `final_byol/`
-------------------------
Straight rename, no internal restructuring, single symlink suffices:
```
mv outputs/byol_runs_nested_v1 outputs/final_byol
ln -s final_byol outputs/byol_runs_nested_v1
```
Verify: `find outputs/final_byol | wc -l` == 3209 (unchanged, `mv` is
lossless on the same filesystem).


Phase 4 — `final_classifiers/`
---------------------------------
Straight rename, same pattern:
```
mv outputs/production_nested_seed2_pbn outputs/final_classifiers
ln -s final_classifiers outputs/production_nested_seed2_pbn
```
Verify: `find outputs/final_classifiers | wc -l` == 7483.


Phase 5 — `outputs/byol_runs/`
---------------------------------
DEFERRED per Decision 1 above. No action this pass beyond the Phase 1.4
copy (already scoped and independent). Revisit once
`production_seed2_v2`/`grids_seed1_v2`/`notebook_v2` are retired.


Phase 6 — update scripts/jobs/notebook to new names + add resolution test
-----------------------------------------------------------------------------
6.1. Exact-string substitution across every file that references an old
   top-level name, old -> new:
   - `hyperparameter_tuning_nested_seed2` -> `grid_byol` (NOTE: only for
     references to the sweep/selection output root — NOT for references
     to the specific moved tuning-view backbone paths, which now live
     under `grid_byol/tuningview/fold<N>/`; those need the path shape
     updated, not just the directory name substituted. I'll handle these
     by hand, not blind sed, since the relative sub-path changed.)
   - `outputs/grids_nested_seed2/heads_v1_pbn` -> `outputs/grid_classifiers/heads`
   - `outputs/grids_nested_seed2/knn_rf_v1_pbn` -> `outputs/grid_classifiers/knn_rf`
   - `outputs/grids_nested_seed2/supervised` -> `outputs/grid_classifiers/supervised`
   - `outputs/grids_nested_seed2_pbn` -> `outputs/grid_classifiers/selection`
   - `byol_runs_nested_v1` -> `final_byol`
   - `production_nested_seed2_pbn` -> `final_classifiers`
   Affected (from the dependency-map pass, ~38 files + the notebook):
   every `jobs/*.sh` and `jobs/byol_hyperparameter_tuning/*.sh` that
   assigns `GRID_DIR=`/`GRIDS_DIR=`/`PROD_DIR=`/`SCORING_DIR=`/
   `SWEEP_RUNS_ROOT=` for any of these trees; `scripts/select_nested_seed2.py`,
   `scripts/check_nested_production.py`, `scripts/compare_pbn_selection.py`,
   `scripts/list_preciseBN_backbones.py`, `scripts/reuse_supervised_pbn.py`,
   `scripts/hyperparameter_sweep/{score_nested_seed2,select_v1_nested_seed2,
   make_latex_table_nested_seed2}.py`, `scripts/plot_forest_seed2_nested.py`,
   `scripts/summarise_production_seed2.py`; `notebooks/classification_nested.ipynb`
   (11 hits, patched line-level per the established large-notebook
   procedure — never `json.load`/`dump` the whole file); the ~15 test
   files that hardcode these tree names, including
   `tests/test_pbn_job_out_dirs_allowed.py` (its `OUTPUT_ROOT_RE` regex
   and the literal assertions need the new names).
   I'll generate the exact file list via grep immediately before editing
   (re-derived fresh, not from the research-pass snapshot, in case
   anything changed), do the substitution via a reviewed Python script
   (print a diff per file before writing), then run the full test suite.
6.2. `ALLOWED_OUTPUT_SUBDIRS` in `train_head.py`/`train_knn_rf.py`/
   `train_supervised.py`: add `"final_classifiers"` (since
   `sbatch_prod_heads_nested_seed2_v1_pbn.sh`/`sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh`'s
   `PROD_DIR` literal will now say `final_classifiers` directly, and
   `tests/test_pbn_job_out_dirs_allowed.py` would otherwise start failing
   the moment those scripts' literals change). Add `"grid_classifiers"`
   only if any *grid* job's `GRID_DIR` literal also gets updated to point
   there (same reasoning). `grid_byol`/`final_byol` don't need an entry —
   nothing ever targets a BYOL output tree via `train_head.py`'s
   `--out-dir` guard (that's `train_byol.py`'s own `--run-dir`/output
   logic, ungated).
6.3. New test: `tests/test_nested_reorg_paths_resolve.py` — for every old
   top-level name (`hyperparameter_tuning_nested_seed2`,
   `grids_nested_seed2`, `grids_nested_seed2_pbn`, `byol_runs_nested_v1`,
   `production_nested_seed2_pbn`), asserts `Path(name).is_symlink()` and
   `Path(name).resolve().is_dir()` (follows through to a real directory,
   catches a dangling/broken symlink). For `grid_classifiers`, also
   asserts the two inner aliases (`heads_v1_pbn`, `knn_rf_v1_pbn`)
   resolve. Static, no dependency on real backbone data existing.


Phase 7 — verification
-------------------------
Rerun `scripts/check_nested_production.py --check all --prod-dir
outputs/final_classifiers` and `scripts/summarise_production_seed2.py
--layout nested --prod-dir outputs/final_classifiers` (same physical
files as before the Phase 4 rename, just a new path). Diff every output
file against the Phase 0 baseline — expect byte-identical results except
for any output that literally embeds the `--prod-dir` string itself (if
any; `grep` the baseline outputs for `production_nested_seed2_pbn` first
to know if this applies). Report pass/fail explicitly, not just "ran
without crashing."


Phase 8 — `outputs/README.md`
--------------------------------
One line per top-level directory: what it holds, which stage/script
writes it, old-name aliases it's reachable under, and a line stating
precise-BN means BatchNorm running statistics recalculated (Ioffe
2017-style, momentum=None cumulative average) over the BYOL training
pool rather than left at their EMA-drifted as-trained values — see
`claude/handover-nested-cv.md` stage 11 for the full mechanism/fix.


Phase 9 — before/after report
--------------------------------
Re-run the same `find | wc -l`, `du -sh`, `lfs quota -g sk036` commands
from Phase 0's baseline capture and report the delta. Expected: total
store file count UNCHANGED or slightly up (archiving creates tar files
alongside removing many small files — net effect is usually a reduction;
report the actual number, don't predict it here) since nothing in this
plan deletes data without a verified tar first, and `outputs/byol_runs/`
(scratch, 15508 files) is untouched per Decision 1.


Execution order / rollback notes
-----------------------------------
- Phases 1-4 can run in any order relative to each other (independent
  trees) but each phase's internal steps are sequential (move before
  symlink, tar+verify before delete).
- Phase 6 (script/job/notebook updates) should happen AFTER phases 1-4
  complete (so the new paths actually exist to test against) but BEFORE
  phase 7 (verification needs the updated `summarise_production_seed2.py`
  if any of its own hardcoded paths changed — check this specifically,
  since it's also the Phase 7 verification tool).
- Every delete in this plan is preceded by a tar + file-count-match
  check, matching the method you specified and the precedent already
  used in the 2026-12-06 Quota Cleanup (`claude/handover-nested-cv.md`
  section 9). Nothing is deleted before its tar is verified.
- Nothing here touches `grids_seed1_v2/`, `production_seed2_v2/`,
  `notebook_v2/`, or (per Decision 1) `outputs/byol_runs/`.


Final report (2026-12-08, after execution)
----------------------------------------------
File count, p3_SUPLAT/outputs/ (store side, excludes scratch-resident
outputs/byol_runs/):
  before: 39638
  after:  27732
  delta:  -11906 (archiving heads_v1 (11232 entries), knn_rf_v1 (673),
          and 70 loose non-pbn selection/table files into 3 tar files
          accounts for nearly all of this -- the fold-1/2/4 backbone
          COPY and every rename/symlink are file-count-neutral or
          additive by only a few dozen entries)

outputs/byol_runs/ (scratch, untouched per Decision 1): 15508 -> 15508
(unchanged)

Group file-count quota (lfs quota -g sk036 /capstor/store/cscs/ska/sk036
-- shared across p1_DRAGNGEN/p2_DCRECLASS/p3_SUPLAT/p4_RELICS, not
p3_SUPLAT-exclusive, so this is a signal not a precise attribution):
  before: 42306 files, 143.3M kbytes (~137GB)
  after:  30411 files, 146021032 kbytes (~139.3GB)
  files delta: -11895 (consistent with the p3_SUPLAT-only count above,
          modulo other sk036 projects' own unrelated activity in between)
  space delta: +~2.6GB (archiving repackages bytes into tar, it doesn't
          shrink them; the fold-1/2/4 backbone COPY into
          grid_byol/tuningview/ is real NEW space -- 3 folds x
          ~166MB of checkpoints + array files each -- this is the
          dominant contributor, not a measurement error)

outputs/ total (store side): 93G (current; no clean isolated before-total
was captured for outputs/ as a whole prior to execution -- per-tree
before sizes are in the "Baseline counts" section above).

Verification (Phase 7): scripts/check_nested_production.py --check all
--prod-dir outputs/final_classifiers --expected-byol-subdir byol_preciseBN
byte-identical to the pre-rename baseline run against
outputs/production_nested_seed2_pbn. scripts/summarise_production_seed2.py
--prod-dir final_classifiers --layout nested: 1085/1085 cells complete
(same as baseline), and long.csv/means.csv/paired.csv/input_comparison.csv
all byte-identical to the pre-rename baseline snapshot.

outputs/README.md: written, one entry per directory per the Phase 8 spec.

Housekeeping caught during execution: several DRY_RUN test/verification
runs of the now-dead non-pbn job scripts (sbatch_grid_heads_nested_seed2_v1.sh,
sbatch_grid_knn_rf_nested_seed2_v1.sh, sbatch_prod_heads_nested_seed2_v1.sh,
sbatch_prod_supervised_nested_seed2_v1.sh) unconditionally `mkdir -p` their
GRID_DIR/PROD_DIR even under DRY_RUN=1 -- this transiently recreated empty
grid_classifiers/heads_v1, grid_classifiers/knn_rf_v1, and
outputs/production_nested_seed2 directories (archived debris, not live
data) during testing. All three were confirmed empty and removed before
this report; be aware any FUTURE DRY_RUN of these dead scripts will
recreate them again harmlessly (empty dirs, zero real content) -- this is
pre-existing script behavior, not something this reorg introduced or
needs to fix.
