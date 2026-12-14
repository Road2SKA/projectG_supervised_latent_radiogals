Handover: nested-CV seed-2 BYOL/head/supervised pipeline

Goal
----
Nested CV: outer = 5 seed-2 KFold folds (outputs/data_splits/2/cross_val_{0-4}/),
inner = each fold's own validation/early-stop split. 32-config BYOL sweep at
sw=0 per fold selects a backbone, which is then used to tune head/supervised
classifiers.

Decision, now fixed: VICReg is ON (the "v1" axis) for every selected config,
by design — VICReg-off ("v0") backbones collapse under supervision (sw>0),
while VICReg-on backbones never collapse at the production config. This
supersedes the earlier all-32-config ("v0 allowed") selection entirely.
Everything below is the v1-restricted pipeline.

Status: the full pipeline (BYOL sweep -> v1 selection -> final backbones ->
heads/supervised tuning grids -> per-fold model selection for all 7 model
groups) is DONE. Nothing has been committed — see "Nothing committed" below.

Pipeline stages, in order, with status
---------------------------------------

1. 32-config BYOL sweep per fold, sw=0 — DONE (job 5537142, all 32x5).
   pd128_qext_v1_wd1e-3_lrconst ("the production config") is reused from the
   existing production backbone (outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/...)
   rather than retrained.

2. Embedding extraction for the other 31 configs — DONE (job 5538323).

3. Scoring (all 32 configs) — scripts/hyperparameter_sweep/score_nested_seed2.py.
   DONE (job 5538367). LogReg-on-encoder macro F1, 0.01 tie tolerance,
   tie-break = prefer pd128 -> VICReg off -> higher wd -> constant LR ->
   alphabetical. Output: outputs/hyperparameter_tuning_nested_seed2/scoring/
   {selection_fold0-4.json, scores_full.csv, lr_encoder_f1_table.csv,
   table_lr_encoder_f1.tex}. This is the UNRESTRICTED (all-32) selection —
   kept on disk for reference, but no longer the one used downstream.

4. v1-restricted re-selection — scripts/hyperparameter_sweep/select_v1_nested_seed2.py
   (+ jobs/byol_hyperparameter_tuning/sbatch_select_v1_nested_seed2.sh). DONE.
   Re-derives selection from the SAME lr_encoder_f1_table.csv, restricted to
   the 16 VICReg-ON configs, same tie rule, tie-break minus the (now-constant)
   VICReg level. Writes selection_v1_fold<i>.json next to (never overwriting)
   score_nested_seed2.py's own files.

   Per-fold result (production = pd128_qext_v1_wd1e-3_lrconst):
     fold 0: pd128_qext_v1_wd1e-3_lrstep   (production NOT tied/selected)
     fold 1: pd128_qext_v1_wd1e-3_lrconst  (production selected, tied)
     fold 2: pd128_qext_v1_wd1e-3_lrconst  (production selected, tied)
     fold 3: pd128_qext_v1_wd1e-3_lrstep   (production NOT tied/selected)
     fold 4: pd128_qext_v1_wd1e-3_lrconst  (production selected, best AND tied)
   So production wins 3/5 folds once restricted to v1 — much stronger than
   its 0/5 showing in the unrestricted comparison.

   make_latex_table_nested_seed2.py was extended to also mark the
   v1-restricted pick with $^\ddagger$ in table_lr_encoder_f1.tex (independent
   of the existing bold/$\dagger$ for the all-32 selection).

5. New split files (train_tuning/earlystop_tuning/train_final/earlystop_final
   idx per fold/fraction) — scripts/make_val_split_cv.py / make_earlystop_splits_cv.py.
   DONE for all 5 folds x 5 fractions. train_byol.py got --fold <i> and a
   _save_or_verify_split() hard guard (crash, don't silently overwrite, if a
   split file already on disk ever disagreed with a freshly-recomputed one).

6. Final sw>0 backbones per fold, v1-restricted —
   jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1.sh.
   DONE (job 5544661, all 65/65 COMPLETED). Each fold trains ITS OWN
   selection_v1_fold<i>.json-selected config at sw in {0.05,0.1,0.5,1,10}@f=1
   and sw in {0.05,0.1}@f in {0.05,0.1,0.25,0.5} (13 (sw,f) pairs x 5 folds).
   sw=0 is never retrained here (reused from stage 1/2's sw=0 backbone, same
   convention as the original job). Output tree: outputs/byol_runs_nested_v1/
   — the ORIGINAL outputs/byol_runs_nested/ (all-32-config selection, now
   superseded) was left untouched, then later packed away entirely (see
   "Quota cleanup" below) since nothing reads it anymore.

   There is also an OLDER, now-superseded
   sbatch_train_final_backbones_nested_seed2.sh (no _v1 suffix) that selected
   over all 32 configs — don't resubmit it, the VICReg decision supersedes it.

   Collapse check (rank < 0.5x that fold's own sw=0 reference rank):
   10/65 flagged. Every fold collapses at sw=10/f=1 (new finding: even
   VICReg-ON backbones aren't immune at the highest supervision weight).
   Plus: fold 0 sw=0.1/f=0.25, fold 2 sw=0.1/f=0.25, fold 3 sw=0.05/f=0.05
   and sw=0.1/f=0.1, fold 4 sw=0.05/f=0.1.

   Rank comparison vs. the OLD production backbone (outputs/byol_runs/
   pd128_qext_v1_wd1e-3_lrconst_sw<sw>_f1/...) in folds 1/2/4 (the folds where
   v1-restricted selection ALSO picked the production config — "same config"
   comparison): bit-for-bit IDENTICAL effective_rank trajectories (checked
   full float precision, entire 300-epoch array, distinct file mtimes so
   genuinely independent runs). Same data-seed/training-seed/hyperparameters
   -> fully deterministic training. Clean validation that the nested-CV
   final-backbone pipeline reproduces the original production sweep exactly
   where configs overlap.

7. Heads tuning grid, v1-restricted —
   jobs/sbatch_grid_heads_nested_seed2_v1.sh. DONE (job 5547475,
   2160/2160 val_metrics.json, 0 test_metrics.json). 432 configs (head
   {linear,h256,h512-256} x input {encoder,projection} x aug {off,
   quart_ext_nonoise} x lr {3e-4,1e-3,3e-3} x wd {0,1e-2,1e-1} x batch
   {64,256} x scheduler {none,plateau}) x 5 folds. Each fold's --run-dir
   resolves from selection_v1_fold<i>.json's sw=0/f=1 backbone (no NEW BYOL
   training needed — that backbone already existed from stage 1/2 for every
   v1 config). --split-mode tuning, --f 1, --seed 1, never --eval-test.
   Output: outputs/grids_nested_seed2/heads_v1/.

   TWO real bugs were found and fixed getting this job to actually complete
   (both worth knowing about for any similar future job):
     a. First submission (job 5544662) FAILED ALL 8 TASKS immediately: GRID_DIR
        pointed at outputs/grids_nested_seed2_v1/heads, but train_head.py has
        a hard-coded --out-dir allowed_roots whitelist that does NOT include
        grids_seed1_v2_v1-style new top-level trees — only a fixed list
        (grids_seed1*, production_seed2*, grids_nested_seed2,
        production_nested_seed2). Fix: GRID_DIR -> outputs/grids_nested_seed2/
        heads_v1 (a SIBLING under the already-whitelisted grids_nested_seed2/
        root, not a new top-level tree). No code/guard changes needed.
     b. Second submission (job 5545124) then hit FileNotFoundError on
        labelled_train_encodings_aug-quart_ext_nonoise.npy for folds 0/3
        (which select pd128_qext_v1_wd1e-3_lrstep from the hpsweep tree, not
        the production backbone): train_head.py's --aug quart_ext_nonoise
        needs a precomputed aug-view extraction (extract_cv_projections.py
        --k-views 10) per (run-dir, fold), and jobs/sbatch_extract_seed2_aug.sh
        only ever did that for the production tree, never for the other 31
        hpsweep configs. Fix: new job
        jobs/byol_hyperparameter_tuning/sbatch_extract_nested_seed2_v1_aug.sh
        (one array task per fold, resolves that fold's v1-selected config the
        same way the heads grid does, idempotent/skips if already extracted —
        folds 1/2/4 already had it via the production tree, only 0/3 needed
        real work). Ran this BEFORE the third (successful) resubmission.
     Lesson for next time: before pointing any grid job at a new output tree,
     grep train_head.py/train_supervised.py for "allowed_roots"; before
     relying on --aug != off for a NON-production backbone, check that
     backbone's data/byol/ for the _aug-<name>.npy files first.

8. Supervised tuning grid — jobs/sbatch_grid_supervised_nested_seed2.sh.
   DONE (job 5541296, 360/360 val_metrics.json, 0 test_metrics.json). 72
   configs (batch{64,256} x scheduler{none,plateau} x aug{off,
   quart_ext_nonoise} x lr{3e-4,1e-3,3e-3} x wd{0,1e-2,1e-1}) x 5 folds.
   No BYOL backbone dependency at all (trains EfficientNet-B0 end to end on
   raw images) — this is why it was scorable long before the heads grid.
   Output: outputs/grids_nested_seed2/supervised/.

9. Per-fold model selection, ALL 7 groups — scripts/select_nested_seed2.py
   (+ tests/test_select_nested_seed2_tie_rule.py,
   tests/test_select_nested_seed2_no_test_access.py). DONE.
   Groups: Supervised (reads grids_nested_seed2/supervised/), Linear/MLP1/MLP2
   x {encoder, projection} (reads grids_nested_seed2/heads_v1/, i.e. the
   v1-restricted grid — NOT the original unrestricted grids_nested_seed2/heads/,
   which was never finished/used downstream). Metric: val_macro_f1 from
   val_metrics.json (the --split-mode tuning "report" F1 on val_idx_f1 — a
   genuinely separate split from early-stopping). Tie rule: 0.01 tolerance,
   tie-break = summarise_grid_seed1.py's select_for_group_v2 (fewest
   trainable params, then aug=='off', then higher wd, then batch=256, then
   scheduler='none') — the v2 (batch/scheduler-aware) rule was chosen
   explicitly over the simpler v1 rule because this grid (unlike the
   original 18/108-config one) sweeps batch/scheduler too. Groups with an
   incomplete grid are skipped cleanly ([SKIP], not an error) — this is how
   Supervised got scored well before the heads grid finished.
   Outputs, all under outputs/grids_nested_seed2/: selection_<group>_fold<i>.json,
   <group>_fold_table.csv, table_<group>.tex (one LaTeX longtable per group,
   bold=selected/fold, $\dagger$=tied/fold).

   Final per-fold selections (all 72/72 configs available everywhere):
     Supervised:        f0 lr3e-3/wd1e-1/bs64/plateau (0.7139) | f1 same (0.6880)
                         | f2 lr3e-3/wd1e-1/bs256/plateau (0.7618)
                         | f3 lr3e-4/wd0/bs256/plateau (0.7210)
                         | f4 lr1e-3/wd1e-1/bs256/none (0.7340)
     Linear_encoder:     f0 off/lr3e-4/wd1e-1/bs64/none (0.6932)
                         | f1 off/lr3e-3/wd1e-1/bs256/plateau (0.6746)
                         | f2 quart_ext_nonoise/lr1e-3/wd1e-1/bs64/none (0.7275)
                         | f3 off/lr3e-3/wd1e-1/bs64/plateau (0.6976)
                         | f4 off/lr3e-3/wd1e-1/bs256/plateau (0.7551)
     Linear_projection:  f0 quart_ext_nonoise/lr1e-3/wd1e-1/bs64/none (0.7111)
                         | f1 off/lr3e-3/wd1e-1/bs64/none (0.6951)
                         | f2 off/lr3e-3/wd1e-1/bs64/plateau (0.7517)
                         | f3 off/lr1e-3/wd1e-1/bs256/none (0.6949)
                         | f4 off/lr3e-3/wd1e-1/bs64/none (0.7190)
     MLP1_encoder:       f0 off/lr3e-4/wd1e-1/bs256/none (0.7392)
                         | f1 off/lr1e-3/wd1e-1/bs64/none (0.6774)
                         | f2 same as f0 (0.7491) | f3 same as f0 (0.7081)
                         | f4 off/lr3e-4/wd1e-2/bs64/none (0.7564)
     MLP1_projection:    f0 off/lr3e-4/wd1e-1/bs64/plateau (0.7485)
                         | f1 off/lr1e-3/wd1e-1/bs64/plateau (0.7202)
                         | f2 quart_ext_nonoise/lr3e-3/wd1e-1/bs256/none (0.7610)
                         | f3 off/lr3e-3/wd1e-1/bs256/none (0.7059)
                         | f4 off/lr3e-4/wd1e-1/bs64/none (0.7419)
     MLP2_encoder:       f0 off/lr3e-4/wd1e-1/bs64/plateau (0.7343)
                         | f1 off/lr3e-3/wd1e-1/bs256/none (0.6906)
                         | f2 quart_ext_nonoise/lr3e-4/wd1e-1/bs256/none (0.7691)
                         | f3 off/lr3e-4/wd1e-1/bs64/none (0.7052)
                         | f4 off/lr1e-3/wd1e-1/bs64/none (0.7538)
     MLP2_projection:    f0 off/lr1e-3/wd1e-1/bs256/none (0.7317)
                         | f1 off/lr3e-4/wd1e-1/bs64/none (0.6977)
                         | f2 off/lr3e-4/wd1e-2/bs256/none (0.7456)
                         | f3 quart_ext_nonoise/lr3e-3/wd1e-1/bs64/none (0.6983)
                         | f4 off/lr1e-3/wd1e-2/bs256/none (0.7627)

   Pattern worth flagging: wd=1e-1 wins almost every single (group, fold)
   selection, and aug=off wins everywhere except fold 2 (which repeatedly
   prefers quart_ext_nonoise). Worth a sensitivity check before trusting
   wd=1e-1 blindly — see the wd investigation below for why ties are common
   at low lr specifically.

wd / optimizer investigation (not a bug)
-----------------------------------------
Observation: wd=0 and wd=1e-2 runs (same other hyperparameters) sometimes
give BIT-IDENTICAL val_macro_f1 and best_epoch. Confirmed --wd DOES reach
AdamW correctly (train_head.py:467 `weight_decay=args.wd`; config.json
records the right value both times; train_loss/val_loss DO differ at every
epoch between the two runs). Explanation: val_macro_f1 is a discrete
(argmax-based) metric; weight decay's effect is a tiny per-step multiplicative
shrink (~1 - lr*wd), which at lr=3e-4 almost never flips a validation
sample's predicted class, so the discrete metric (and therefore best_epoch,
which is selected by it) comes out identical even though the underlying
continuous losses genuinely differ. Measured: 86/360 (23.9%) of wd-pairs in
the heads_v1 grid are exactly identical, dropping monotonically with lr
(40.0% at lr=3e-4, 20.0% at lr=1e-3, 11.7% at lr=3e-3) — exactly the
predicted pattern, confirming the mechanism rather than a wiring bug.

Per-run file count: train_head.py / train_supervised.py write exactly 4
files per tuning run (config.json, history.json, val_metrics.json,
val_probs.npy) — no plots, ever; model.pt/test_metrics.json/test_probs.npy
are already gated behind --save-checkpoint/--eval-test, neither passed by
any grid job. Nothing to trim without losing the history.json per-epoch
trail (which is exactly what diagnosed the wd question above) — a
--no-history flag was discussed and explicitly declined.

Quota cleanup (2026-12-06)
---------------------------
$PERSIST_DIR (/capstor/store/cscs/ska/sk036) hit its file-count quota
(49984/50000) mid-pipeline, which is what caused the first heads-grid
mkdir failures before the allowed_roots bug was even found. Investigated
and packed 9 superseded/diagnostic trees into plain (uncompressed — gzip of
the 8.2GB byol_runs_nested tree timed out, and disk SPACE was never the
constraint, only file count) tar files, each verified (source file count ==
`tar -tf` entry count) before the originals were removed:
  outputs/byol_runs_nested/byol_runs.tar        (1757 files; VICReg-off final
                                                  backbones, superseded by _v1)
  outputs/grids_seed1/runs.tar                  (824; old seed-1 grid)
  outputs/grids_seed1_test/runs.tar             (764)
  outputs/grids_seed1_v2/runs.tar               (9552)
  outputs/grids_seed1_regression/runs.tar       (18)
  outputs/production_seed2/runs.tar             (3228; v1 production, superseded by _v2)
  outputs/production_seed2_v2/_invalid_wrong_backbone/fractions.tar (480)
  outputs/hyperparameter_tuning_nested_seed2/figures_umap.tar (1860; PNG plots
                                                  only — data/umap/*.parquet,
                                                  read by scripts/plot_umap.py,
                                                  was NOT touched)
  outputs/byol_runs_nested_v1/figures_umap.tar  (780; same figures/umap-only
                                                  scoping, byol_runs_nested_v1
                                                  itself is the live deliverable
                                                  and was otherwise untouched)
Checked every job script AND notebooks/classification_v2.ipynb (the only
notebook that references any of these trees) before packing. Live
dependencies were preserved as loose files rather than archived:
  - every root-level selection*.json/table_*.tex/grid_*.csv in grids_seed1/,
    grids_seed1_test/, grids_seed1_v2/ (grids_seed1_v2/selection_main.json
    specifically is read by classification_v2.ipynb)
  - 4 KNN/RF seed_1/config.json files, copied to the new sibling
    outputs/grids_seed1_v2/_live_knn_rf_configs/ — jobs/sbatch_prod_knn_rf_seed2_v2.sh
    was updated to point GRIDS_HEADS_DIR there instead of the now-archived
    grids_seed1_v2/heads/ (verified the resolution still works)
  - outputs/production_seed2/summary/ (paper-table outputs, kept whole)
  - outputs/production_seed2_v2/_invalid_wrong_backbone/README.txt
Also removed two trivial debris entries: outputs/hyperparameter_tuning (a
stale symlink to scratch, not a real directory) and the leftover
outputs/grids_nested_seed2_v1/ (empty, from the allowed_roots bug above
before the GRID_DIR fix).
Result: df -i went from 49984/50000 (16 free) to 26466/50000 (23534 free).
byol_runs/ (11977 files, the single biggest tree) was explicitly NOT touched
— it's the actively-read production backbone.

10. Early-stop contamination fix ("labelfix", 2026-12-07)
----------------------------------------------------------
Bug: for sw>0 cells, train_byol.py's supervised "friend loss" forward pass
during BYOL pretraining saw labels for the WHOLE --f-label pool, including
the samples that a later head/supervised run's --split-mode final would
use as earlystop_final (its early-stopping monitor set, carved out of
that same pool). So the backbone had already learned to separate exactly
the images the head later "validates" early-stopping against — inflating
val_accuracy (the early-stop monitor metric) to ~0.96-1.00 for sw>0 cells,
nothing like a genuine held-out signal.

Fix: --labelled-pool-restrict-file added to train_byol.py (see its own
--help) — when given a split file (e.g. train_final_idx_f{f}.npy), ONLY
images in that file expose their label to the friend loss; images in the
broader --f-label pool but NOT in that file (i.e. earlystop_final) are
routed through as pixels-only, exactly like test images already were.
Does not change labelled_train_idx_f{f}.npy or its embeddings — only
which samples' labels reach the friend loss during pretraining. Backbones
retrained this way are suffixed _labelfix
(jobs/byol_hyperparameter_tuning/sbatch_train_final_backbones_nested_seed2_v1_labelfix.sh)
and live alongside (not overwriting) the pre-fix backbones under
outputs/byol_runs_nested_v1/byol_runs/ -- sw=0.0 is untouched (sw=0
training is label-independent, so this bug never applied to it; it keeps
resolving to the original, unsuffixed backbone).

Before/after early-stop accuracy (scripts/check_nested_production.py's
--check val-accuracy, print_val_accuracy_table()'s own stated
expectation): sw>0 "old" (pre-labelfix, un-suffixed path) ~0.96-1.00;
sw>0 "new" (_labelfix path) falls to roughly the sw=0.0 reference level
(~0.8) once the fix is in place — i.e. the contamination fully explained
the inflated old numbers, not a separate issue. jobs/sbatch_prod_heads_nested_seed2_v1.sh
/ sbatch_prod_knn_rf_nested_seed2_v1.sh were updated to read from the
_labelfix backbone for every sw>0 cell (resolve_backbone_dir()'s
unconditional suffix), with a backbone guard (assert_backbone_matches())
that hard-exits if a result's backbone doesn't match (sw, f) AND the
_labelfix rule -- scripts/check_nested_production.py's contamination
check / scripts/summarise_production_seed2.py's --layout nested reuse
the same guard (is_prelabelfix_contaminated()) so a stale pre-fix result
can never silently slip into a summary.

11. BatchNorm running-stat collapse + precise-BN recalibration (2026-12-07/08)
-------------------------------------------------------------------------------
Separate bug from labelfix, found while diagnosing a production head
collapsing to one class on one specific backbone. Mechanism: EVERY
train-mode forward pass through model.online_encoder/online_projector
during pretraining updates their BatchNorm running stats via PyTorch's
default EMA (momentum=0.1) -- including the friend loss's forward pass,
which only ever sees the (small, label-restricted since labelfix)
labelled subset of each batch. That updates the SAME shared running
statistics as the large, representative "aug" pass, with the SAME
momentum weight, gated only on supervision_weight being NONZERO -- never
on its MAGNITUDE, so sw=0.05 exposes BN to this exactly as much as
sw=10. The drifted running average is then what EVAL-mode extraction
(train_head.py's data/byol/*.npy) reads -- but train-mode forward passes
(e.g. the live per-epoch [COLLAPSE CHECK] RankMe in train_byol.py's
history) always use the batch's own live statistics, so they NEVER catch
this; only the saved embeddings do.

Scanned all 95 backbones' SAVED (eval-mode) projections for standardized
RankMe (effective_rank on the per-dimension z-scored array -- raw RankMe
is dominated by a few huge-scale dimensions and understates real
collapse, confirmed on the encoder's 1280-dim space specifically):
14/65 _labelfix (sw>0) backbones collapsed (rank ~1-8) vs 0/30 (the 25
sw=0.0 backbones + the 5 tuning-view backbones the heads grid used) --
0/30 confirms the mechanism is exactly as predicted: sw=0 training never
runs the friend-loss forward pass at all (gated on sw>0), so it can never
drift BN this way, regardless of backbone or fold.

Fix (no retraining): scripts/recalibrate_bn.py -- "precise BN" (Ioffe
2017-style recipe, same as torchvision's own torch.optim.swa_utils.update_bn):
reset every BatchNorm module's running stats in online_encoder/
online_projector (NOT target_encoder/target_projector -- never read by
extraction, left untouched), set momentum=None (TRUE cumulative average,
not EMA), then run train-mode no_grad forward passes over the model's OWN
self-supervised training pool (train_index u unlabelled_index u
test_index, unaugmented, no new images, no labels). Saves a sibling
byol_model_best_preciseBN.pt, never overwrites the original checkpoint.

4-backbone validation check before scaling up: 2 confirmed-collapsed
backbones (labelfix_fold1_sw0.5_f1, labelfix_fold2_sw0.05_f0.05) + 2
confirmed-healthy ones (sw0_fold1_f1, labelfix_fold1_sw0.1_f1), each
recalibrated then re-extracted then scored with a quick LogReg macro F1
sanity check. Dramatic recovery for the 2 collapsed backbones (~0.22-0.31
-> ~0.60-0.72); negligible change for the 2 already-healthy ones --
confirms the fix targets exactly the broken backbones and doesn't perturb
healthy ones.

For FUTURE training: train_byol.py now runs precise-BN recalibration at
the end of every run BY DEFAULT (--no-precise-bn to disable) -- the
as-trained byol_model_best.pt is saved first and left untouched, a
recalibrated byol_model_best_preciseBN.pt sibling is written, and ALL
data/byol/*.npy embeddings from that point on are extracted from the
RECALIBRATED model -- so data/byol_preciseBN/ as a separate subdir is
only needed for retroactively fixing OLD (pre-this-flag) checkpoints, not
for anything trained from now on. The per-epoch [COLLAPSE CHECK] was also
extended with a SECOND check, right after projections are saved: eval-
mode standardized RankMe on the actual saved train/test projection
arrays, flagging (printed WARNING, not a hard exit) if either falls below
10 -- this is the check that would have caught the original bug, unlike
the pre-existing live-batch one.

12. production_nested_seed2_pbn/ -- the precise-BN production pipeline (2026-12-08)
--------------------------------------------------------------------------------------
New parallel tree, NOT overwriting production_nested_seed2/ (kept whole
for audit). Pieces, all DRY_RUN-verified before submission, Supervised
results COPIED (not rerun -- it never reads BYOL embeddings, so precise-BN
recalibration cannot change its results):
  - scripts/list_preciseBN_backbones.py -- enumerates the 95 backbones
    (65 _labelfix + 25 sw=0 + 5 tuning-view) needing recalibration;
    --indices {independent,dependent} prints the exact sbatch --array=
    index lists for the two-pass split below.
  - jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh --
    the recalibration array (--array=0-94). 20 of the 95 entries
    (sw=0.0 at f<1) have NO checkpoint of their own (sw=0 training is
    f-independent) and reuse their OWN fold's sw=0.0/f=1 checkpoint --
    an intra-array ordering dependency with no guarantee within one
    SLURM array, so this is split into two chained sub-arrays
    ("independent": 75 entries, no ordering requirement; "dependent": the
    20 sw=0/f<1 entries, afterok on the independent array) for zero
    planned failures.
  - jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh / sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh
    -- rerun the tuning grids on the 5 recalibrated tuning-view backbones
    (data/byol_preciseBN/ instead of data/byol/), into NEW sibling dirs
    heads_v1_pbn/knn_rf_v1_pbn.
  - jobs/byol_hyperparameter_tuning/sbatch_select_pbn_nested_seed2.sh --
    re-selects per (group, fold) over the pbn grids, into
    outputs/grids_nested_seed2_pbn/ (Supervised excluded -- reused
    unchanged). scripts/compare_pbn_selection.py diffs the new selections
    against the pre-recalibration ones.
  - jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh / sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh
    -- final heads/KNN-RF training against ALL 90 recalibrated production
    backbones, using the pbn-grid-selected hyperparameters, into
    outputs/production_nested_seed2_pbn/.
  - scripts/reuse_supervised_pbn.py -- copies (shutil.copytree, NOT a
    symlink -- production_nested_seed2/ is slated for archiving later,
    which would break a symlink) the 35 existing Supervised results
    straight into the new tree.
  - scripts/check_nested_production.py / scripts/summarise_production_seed2.py
    --layout nested both already worked against the new tree via their
    existing --prod-dir parameter with NO code changes needed; added one
    new check_nested_production.py check, --check byol-subdir
    (--expected-byol-subdir byol_preciseBN), which reads config.json's new
    "byol_subdir_name" field (added to train_head.py's/train_knn_rf.py's
    config.json alongside their new --byol-subdir-name flag) and flags
    any pbn-tree result that silently fell back to the un-recalibrated
    embeddings.

Submitted via jobs/submit_pbn_chain.sh (sbatch --parsable + --dependency=
afterok chain: recal_indep -> {recal_dep, grid_heads, grid_knnrf} ->
select -> {prod_heads, prod_knnrf}), job IDs 5564402-5564410 (9 IDs in
that range -- TODO: confirm via `sacct -j 5564402-5564410` which ID maps
to which of the chain's 7 sbatch calls; not re-derived from this session
alone). Three lightweight CPU-only reporting steps are deliberately NOT
part of the sbatch chain -- run by hand once their listed job(s) finish
(submit_pbn_chain.sh prints the exact commands):
  - scripts/merge_rankme_csv.py (after recal_indep AND recal_dep)
  - scripts/compare_pbn_selection.py (after select)
  - scripts/check_nested_production.py --check all + scripts/summarise_production_seed2.py
    --layout nested (after prod_heads AND prod_knnrf)

Preparation-only work done WHILE this chain runs (no jobs submitted, no
file the chain depends on touched, outputs/ untouched) -- new files,
none run yet since the data they read doesn't exist until the chain
finishes:
  - notebooks/classification_nested.ipynb (copy of classification_v2.ipynb,
    pointed at production_nested_seed2_pbn/summary/ and
    grids_nested_seed2_pbn/). Two real gaps flagged inline (markdown
    cells, not fixed): (a) there is no input_comparison.csv for the
    nested tree at all (summarise_production_seed2.py's --layout nested
    never writes one) -- Section 3's dumbbell-plot cell still points at
    the old v2 path and will FileNotFoundError if run; (b) nested's
    long/means/paired.csv carry an explicit "input" column with BOTH
    encoder and projection rows per cell (unlike v2's pre-filtered-to-
    one-input rows) -- every Section-4 cell filters by (task, model, sw,
    f) only, so each one will silently mix both inputs together unless a
    `.input=="encoder"` filter is added first.
  - scripts/plot_forest_seed2_nested.py, plot_encoder_vs_projection_nested.py,
    backfill_checkpoints_nested.py, noise_robustness_nested.py -- nested
    siblings of the corresponding _v2.py scripts, --prod-dir (default the
    pbn tree) + --byol-subdir (default byol_preciseBN, read from each
    run's own config.json "byol_subdir_name" where available) instead of
    hardcoded v2 paths. Not pure renames -- nested's paired.csv comparison
    strings have no "task" discriminator at all (a real schema gap, not
    introduced here -- flagged with a hard raise if it ever actually
    collides, see plot_forest_seed2_nested.py's _lookup() docstring), and
    there is no input_comparison.csv (plot_encoder_vs_projection_nested.py
    reconstructs the same per-input mean+68%-interval statistic directly
    from long.csv instead). All four have tests against fake trees
    (never run against real data -- none exists yet).

13. Quota exhaustion and recovery (2026-12-08)
------------------------------------------------
jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh (job 5564406) failed all 8
array tasks with Errno 122 (EDQUOT). The LIMITING quota is NOT the
filesystem-wide `df -i` number (that reports ALL users on the Lustre
backend) -- it is the GROUP file-count quota for sk036
(`lfs quota -g sk036 /capstor/store/cscs/ska/sk036`), shared across every
project under that group (p1_DRAGNGEN, p2_DCRECLASS, p3_SUPLAT,
p4_RELICS), default limit 50000. p3_SUPLAT alone was using ~47700 of
that; the group total had crept to 50417. Also note: the repo's own
`outputs/byol_runs` is a symlink to `/capstor/scratch/cscs/mbredber/...`
-- a DIFFERENT filesystem/quota entirely, irrelevant to this limit.

Recovery, in order:
  1. Removed jobs/sbatch_grid_heads_nested_seed2_v1_pbn.sh's partial
     output (heads_v1_pbn/, 6943 files from the failed run) -- garbage
     from a known-failed job, about to be fully redone anyway. This also
     doubled as the only way to free enough inodes to even CREATE a tar
     file (0 free inodes at the time -- every mkdir/tar attempt failed
     with the same EDQUOT until this was done first).
  2. Archived (tar, verify member-count == live file-count, THEN rm -rf
     the originals -- same procedure as the 2026-12-06 quota cleanup):
       outputs/_archive/byol_runs_nested_v1_prelabelfix_sw_gt_0.tar
         26 dirs / 1719 files -- every pre-labelfix sw>0 backbone dir
         under byol_runs_nested_v1/byol_runs/ (superseded by the
         _labelfix retrain, stage 10). Every _labelfix dir and every
         sw=0.0 dir was left untouched.
       outputs/_archive/production_nested_seed2.tar
         14964 files -- the WHOLE pre-pbn production tree (superseded by
         _pbn; its Supervised results were already copied out by
         scripts/reuse_supervised_pbn.py before this).
     Note both tars had to be created FLAT directly under outputs/_archive/
     (no new subdirectory) for the same free-inode-bootstrapping reason
     as step 1 -- creating a new directory costs an inode too.
  3. scripts/check_nested_production.py's one hard failure point (--prod-dir
     not existing -> sys.exit) was changed to a NOTE + continue -- every
     per-result check already tolerated missing files, so this makes the
     script still produce a (correctly all-missing) report against an
     archived/removed tree instead of refusing to run at all.
  4. --minimal-outputs added to train_head.py/train_knn_rf.py: skips
     history.json/val_probs.npy/test_probs.npy, keeps config.json +
     val_metrics.json/test_metrics.json -- the only files
     scripts/select_nested_seed2.py reads. model.pt was already opt-in
     (--save-checkpoint, never passed by grid jobs) so nothing to change
     there. Wired into sbatch_grid_heads_nested_seed2_v1_pbn.sh and
     sbatch_grid_knn_rf_nested_seed2_v1_pbn.sh only -- NOT the production
     job scripts, since production results ARE reused later (noise-
     robustness, backfill-checkpoints). Cuts the heads grid's per-run
     footprint from 4 files to 2 (~11200 -> ~6900 files for the full
     432x5 grid).
  Result: group file count 50417 -> 26796 (23204 free) after steps 1-2
  alone.

Second, separate bug found while verifying the recalibration array
(5564402/5564403) and KNN/RF grid (5564407) completed cleanly despite the
quota failure -- NOT a quota issue, pre-existed it: 94/95 precise-BN
backbones were fully complete; labelfix_fold2_sw0.05_f0.05 (array index
36) was missing labelled_train_projections_aug-quart_ext_nonoise.npy.
Cause: sbatch_recalibrate_bn_nested_v1.sh's "[SKIP extract]" check only
ever tested for labelled_train_projections.npy -- that file already
existed from an earlier, pre-dated manual dry-check of this exact
backbone (part of the original 4-backbone collapse-diagnosis check, done
without --augmentation), so the real array task silently skipped
extraction entirely and never produced the aug file needs_aug=1 actually
required. Fixed: the skip check now verifies ALL 6 base arrays PLUS the
aug array when needs_aug=1 before skipping -- a single missing file (even
if everything else is present) now correctly re-triggers extraction.
Re-running extract_cv_projections.py in that case is safe and cheap: it
has its own internal per-file skip logic (clean vs aug extraction are
independently resumable there), so it backfills only the missing aug
view, never re-touching the already-correct base arrays. The stale
rankme_rows/labelfix_fold2_sw0.05_f0.05.csv (computed from the incomplete
extraction) and the incomplete data/byol_preciseBN/ dir for that one
backbone were deleted (its byol_model_best_preciseBN.pt was KEPT -- its
"preciseBN_recalibrated_from"/"preciseBN_pool_size" checkpoint fields
confirmed it came from the real scripts/recalibrate_bn.py procedure, not
something ad hoc). The other 3 manually-dry-checked backbones
(labelfix_fold1_sw0.1_f1 idx 27, labelfix_fold1_sw0.5_f1 idx 28,
sw0_fold1_f1 idx 35) were checked the same way and are all fully
complete with correctly-provenanced checkpoints -- no further cleanup
needed.

Resubmission plan once this is confirmed: a single-task recalibration
re-run (--array=36) first, then grid_heads_pbn (fully redone, no partial
state left) -> select_pbn -> {prod_heads_pbn, prod_knn_rf_pbn} waiting on
afterok of BOTH select_pbn and the index-36 recalibration task. This is
now running: grid heads 5565866 -> select 5565867 -> {prod heads 5565868,
prod KNN/RF 5565869}.

14. RankMe merge results + paired.csv task column + input_comparison.csv for nested (2026-12-08)
----------------------------------------------------------------------------------------------------
While the chain above runs, three more pieces (no job touched, no file
the running chain depends on edited):

scripts/merge_rankme_csv.py run for real (95/95 rows). Mean standardized
RankMe before -> after, by sw (encoder / projection):
  sw=0.0  (n=25): enc 445.0 -> 442.0   proj  62.3 -> 69.2
  sw=0.05 (n=25): enc 379.9 -> 386.3   proj  32.0 -> 54.4
  sw=0.1  (n=25): enc 313.9 -> 330.6   proj  33.7 -> 49.8
  sw=0.5  (n=5):  enc 397.5 -> 388.5   proj  38.6 -> 49.2
  sw=1.0  (n=5):  enc 303.4 -> 310.0   proj  28.4 -> 31.9
  sw=10.0 (n=5):  enc 358.5 -> 321.8   proj  23.8 -> 23.4
  tuningview (n=5, no single sw): enc 595.7 -> 593.8   proj 62.6 -> 70.2
0/95 backbones still show standardized RankMe < 10 (encoder or
projection) after recalibration -- confirms recalibration resolved every
flagged case from stage 11's scan, nothing newly collapsed either.

Found and fixed a second, independent schema gap while preparing the
next pieces (not a quota or recalibration issue): write_paired_csv_nested()'s
"comparison" string (model/input/sw/f only) has no "task" component, so
two different tasks sharing the same (model, input, sw, f) -- e.g. "wsup"
and "fri_vs_frii" both at sw=0.1/f=1/encoder -- produce IDENTICAL
comparison strings with nothing in paired.csv to tell them apart
afterwards. Fixed by adding an explicit "task" column to every
write_paired_csv_nested() row (scripts/summarise_production_seed2.py) --
consumers must now filter on (comparison, metric, task) together.
scripts/plot_forest_seed2_nested.py's _lookup() was updated to actually
use it (previously it only detected the collision and raised; now it
disambiguates correctly). classification_nested.ipynb's Section 4.4
(`_v2_lookup`) had the SAME issue PLUS a second, more serious one: its
comparison-string construction was still in v2's OLD format
(`f"{clf} (w_sup=0.1) vs Supervised"`), which can never match ANYTHING in
nested's paired.csv at all (not even the wrong row -- zero rows, silently
empty plots) -- rewritten to nested's actual format plus the task filter.

input_comparison.csv did not exist for the nested layout at all before
today (main_nested() never called an equivalent of
write_input_comparison_csv()). Added write_input_comparison_csv_nested()
-- same two row kinds ("per_input": mean + 68% interval; "paired":
projection vs encoder on Macro F1) and same statistics as v2's version,
but general over every (task, model, sw, f) cell actually present
(matching write_paired_csv_nested()'s own "general, not v2's one fixed
cell" requirement) rather than v2's single fixed (task=wsup, f=1, sw in
{0.0, 0.1}) cell -- nested always carries both encoder and projection as
parallel rows already, unlike v2's pre-filtered rows. Also carries an
explicit "task" and "f" column (v2's version needed neither, both were
fixed constants there). Wired into main_nested(); Supervised excluded (no
--input axis).

classification_nested.ipynb patched line-level (not run -- the data these
cells read doesn't exist until the running chain finishes):
  - Section 3 (encoder vs projection dumbbell): now reads
    production_nested_seed2_pbn/summary/input_comparison.csv (the new
    file above) instead of the old v2 path, with an explicit
    task/sw/f filter (default wsup/0.0/1 -- same comparison point the v2
    cell plotted) added before building the per-(model,input,metric)
    dict, since nested's input_comparison.csv is NOT pre-filtered to one
    cell the way v2's is.
  - Section 4 (5 cells: v2_sec41_code, v2_sec41b_code, v2_sec43_code,
    v2_sec44_table, v2_sec44_code): each now filters explicitly on
    input=="encoder" (a new shared `_input4 = "encoder"` set once in the
    v2_sec4_load cell, matching v2's own main-figure input choice) in
    addition to the existing task/model/sw/f filters -- without this,
    nested's long/means/paired.csv (which carry both encoder and
    projection rows per cell, unlike v2's pre-filtered rows) would
    silently double-count both inputs together. v2_sec44_code's
    `_v2_lookup` additionally got the comparison-string-format + task-
    column fix described above.
  - Section 5 (confusion matrices): `_v2_resolve_model_dir()`/
    `_v2_load_fold_probs_labels()` rewritten for the nested
    `<task>/<GROUP_TAG>/sw<sw>_f<f>[_labelfix]/cross_val_<i>/` layout --
    GROUP_TAG (e.g. "Linear_encoder") already encodes model+input, so no
    config.json probe across two candidate paths is needed (unlike v2's
    plain-then-"_input-encoder"-suffix try); sw>0 always resolves to the
    _labelfix suffix. Supervised resolves to task="fractions"/group
    "Supervised" (capitalised), matching nested's own naming, same as v2's
    own hardcoded "fractions" convention for it.
  Every touched cell was ast.parse()-checked (syntax only, never
  executed) and the whole notebook re-validated as JSON after each patch
  -- same large-notebook surgical-line-edit procedure as before (never
  json.load/dump the whole file).

Tests: scripts/summarise_production_seed2.py's new task column +
write_input_comparison_csv_nested() (6 new tests in
tests/test_summarise_production_seed2_nested.py) and
plot_forest_seed2_nested.py's task-aware _lookup() (existing tests'
fixtures updated to carry a "task" column + 3 new tests in
tests/test_plot_forest_seed2_nested.py) -- full suite 346 passed, 40
skipped (all in tests/test_nested_seed2_v1_labelled_set_consistency.py,
correctly skipping on the pre-labelfix backbone dirs archived in stage
13 -- by design, not a regression) -- same 2 pre-existing unrelated
failures ignored as always.

15. allowed_roots fix for production_nested_seed2_pbn + selection diff +
    resubmission (2026-12-08)
----------------------------------------------------------------------
Grid heads 5565866 and select 5565867 both succeeded (50/50
selection_<group>_fold<i>.json written under grids_nested_seed2_pbn, .err
empty). Prod heads 5565868 and prod KNN/RF 5565869 both FAILED
immediately on every task: "--out-dir must be inside one of [...]" --
production_nested_seed2_pbn had never been added to train_head.py's /
train_knn_rf.py's / train_supervised.py's allowed_roots whitelist when
the _pbn production tree was first designed.

Fix: refactored the function-local allowed_roots list (previously
duplicated identically inside each script's main()) into a module-level
constant ALLOWED_OUTPUT_SUBDIRS, defined right after each script's
F_CHOICES line, so it's importable without invoking main(). Added
"production_nested_seed2_pbn" to the list in all three scripts
(train_head.py, train_knn_rf.py, train_supervised.py). Confirmed
grids_nested_seed2_pbn needs NO entry -- grep -rn "grids_nested_seed2_pbn\b"
jobs/ scripts/ shows it's only ever a READ source (GRIDS_DIR, plural, for
selection_<group>_fold<i>.json) or select_nested_seed2.py's own --out-dir,
which has no allowed_roots guard at all.

New regression test: tests/test_pbn_job_out_dirs_allowed.py. Pure static
text-parsing (no subprocess, no real-cluster-data dependency) -- parses
every jobs/*_pbn.sh script's GRID_DIR=/PROD_DIR= assignment via regex and
asserts the extracted outputs/<subdir> is in ALLOWED_OUTPUT_SUBDIRS, plus
a cross-script-drift check that all three scripts' lists stay identical.
6 tests, all passing. Confirmed via an in-memory-only simulation (not a
file write) that removing production_nested_seed2_pbn from a freshly
imported copy of the list would have failed this test pre-fix.

Selection diff (compare_pbn_selection.py, old=grids_nested_seed2,
new=grids_nested_seed2_pbn, output: outputs/logs/nested_v1/select_pbn/
pbn_selection_diff.csv): 41/50 selections changed overall, 0 cells scored
on only one side. Breakdown:
  head groups:  Linear_encoder 4/5, Linear_projection 5/5, MLP1_encoder
                4/5, MLP1_projection 5/5, MLP2_encoder 5/5,
                MLP2_projection 5/5  -> 28/30
  knn/rf groups: KNN_encoder 5/5, KNN_projection 5/5, RF_encoder 3/5,
                RF_projection 0/5  -> 13/20
Notable: RF_projection is the only group with ZERO selection changes
across all 5 folds after recalibration -- worth keeping in mind when
interpreting any RF_projection production results as "unaffected by
preciseBN" vs. the other 9 groups.

Confirmed the two failed production jobs wrote nothing: file count under
production_nested_seed2_pbn/ unchanged at 295 (matches the pre-existing
Supervised-only copy), 0 non-Supervised test_metrics.json files found.
One loose thread investigated and closed: an empty summary/ subdirectory
exists there, mtime Dec 7 22:03 -- predates today's job failures, a
harmless pre-existing artifact from an earlier session, not something
5565868/5565869 created. No cleanup needed.

DRY_RUN both production scripts across all 5 folds post-fix: prod_heads
(990 [CMD] lines, 198/fold) and prod_knn_rf (60 [CMD] lines, 12/fold) --
zero ERROR/"must be inside one of" lines in either, all --out-dir roots
resolve to production_nested_seed2_pbn, all 5 folds reported "Done" per
script. Confirmed both scripts' --output/--error log dirs
(outputs/logs/nested_v1/prod_heads_pbn/, prod_knn_rf_pbn/) already exist
on disk, so no mkdir -p needed before resubmission.

Resubmission (no --dependency needed -- recalibration, grids, and
selection are all already confirmed complete):
  sbatch jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh
  sbatch jobs/sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh

Tests: tests/test_pbn_job_out_dirs_allowed.py (6 new tests, described
above).

Testing
-------
Full suite: 213 passed (same 2 pre-existing, unrelated failures as before:
test_ijepa_mask_sampler.py, test_class_weights.py — both ignored, not
caused by any of this work). New test files this round:
  tests/test_select_v1_nested_seed2.py
  tests/test_train_final_backbones_nested_seed2_v1_dry_run.py
  tests/test_grid_heads_nested_seed2_v1_dry_run.py
  tests/test_select_nested_seed2_tie_rule.py
  tests/test_select_nested_seed2_no_test_access.py
Two of these needed a fix mid-conversation for the same underlying lesson:
a dry-run test that asserts exact DRY_RUN output (e.g. "exactly 1 [CMD]
line") will spuriously fail once a REAL (non-dry) submission of that same
job has partially completed and left real val_metrics.json/figures on
disk that the resumability skip-logic now legitimately reports as SKIP
instead of CMD. Assert on (CMD + SKIP) together, not CMD alone, whenever a
job script is resumable and might be dry-run-tested after a real partial
run.

Gotchas worth knowing
----------------------
- Logs to KEEP go in a subfolder of outputs/logs/, never loose at the top
  level (user periodically clears loose files there -- this already
  deleted the labelfix retrain logs mid-investigation once). For this
  pipeline: outputs/logs/nested_v1/<stage>/ (e.g. preciseBN/,
  grid_heads_pbn/, prod_heads_pbn/). sbatch does NOT create missing
  --output/--error directories -- `mkdir -p` it before submitting (every
  job script in stage 11/12 does this itself, or notes it in its header).
  See CLAUDE.md's "SLURM log placement" section for the full rule.
- outputs/ in the repo is a symlink to $PERSIST_DIR/outputs
  (/capstor/store/cscs/ska/sk036/p3_SUPLAT) — same physical files either way.
- train_head.py / train_supervised.py have a hard-coded --out-dir
  allowed_roots whitelist (grep for "allowed_roots" in either file before
  pointing any new job at a new top-level outputs/ tree).
- --aug quart_ext_nonoise requires a PRE-EXTRACTED labelled_train_*_aug-
  quart_ext_nonoise.npy per (run-dir, fold) — not generated by train_head.py
  itself, only by extract_cv_projections.py --k-views 10. Check before
  assuming a non-production backbone has it.
- configuration_log.txt gets clobbered when multiple folds share a
  run_name (common, since several folds often pick the same config) —
  cosmetic only, per-fold artifacts live under cross_val_<i>/ and are fine.
- Login node occasionally kills sustained multi-core CPU jobs (confirmed
  pre-existing, environment flakiness, not a code bug) — score_nested_seed2.py
  and similar CPU-heavy scripts should go through sbatch, not direct
  python on the login node.
- Nothing has been committed — every new file is untracked, every modified
  file uncommitted, per explicit instruction throughout this whole effort.

16. Production confirmed complete/audited; job-script archiving; notebook
    executed for real; main results (2026-12-08)
---------------------------------------------------------------------------
Prod heads/KNN-RF (resubmitted at the end of stage 15) finished and were
independently confirmed complete and audited: 990/35/60 non-Supervised
cells (heads/KNN-RF) + Supervised, no pre-labelfix contamination flagged.
production_nested_seed2_pbn/ (now outputs/final_classifiers/ post-reorg,
see outputs/README.md) is the final deliverable; outputs/README.md's
reorg (also 2026-12-08) is the authoritative map of current paths --
anything below uses the NEW names (final_classifiers/, grid_classifiers/,
grid_byol/, final_byol/), not the old symlinked ones.

a. Job-script archiving. Moved 6 superseded non-pbn job scripts into the
   new jobs/_archive/ (did not exist before): sbatch_grid_heads_nested_seed2.sh
   (unrestricted all-32, never finished/used), sbatch_grid_heads_nested_seed2_v1.sh,
   sbatch_grid_knn_rf_nested_seed2_v1.sh, sbatch_prod_heads_nested_seed2_v1.sh,
   sbatch_prod_knn_rf_nested_seed2_v1.sh (all four superseded by their
   _pbn siblings), and jobs/byol_hyperparameter_tuning/sbatch_select_knn_rf_nested_seed2.sh
   (superseded by sbatch_select_pbn_nested_seed2.sh, which selects both
   heads and KNN/RF over the pbn grids). NOT touched: sbatch_grid_supervised_nested_seed2.sh
   / sbatch_prod_supervised_nested_seed2_v1.sh (no pbn counterpart exists --
   Supervised has no BYOL dependency, so it was never rerun, just copied;
   these two scripts are still the live/only version) and every BYOL
   backbone-training/extraction script under jobs/byol_hyperparameter_tuning/
   (a different pipeline stage where the pbn/non-pbn distinction doesn't
   apply -- recalibration happens AFTER training, not during it).

   Three tests referenced the moved scripts by path:
   tests/test_grid_heads_nested_seed2_dry_run.py (already module-skipped
   pre-archiving, since its sweep-tree dependency was archived in the
   2026-12-06 reorg -- SCRIPT path updated to jobs/_archive/ for
   consistency, stays skipped), tests/test_grid_heads_nested_seed2_v1_dry_run.py
   (SCRIPT path updated to jobs/_archive/; re-ran all 7 tests and they
   still pass as-is -- the resolution logic it exercises and the data it
   reads, grid_byol/selection/ + grid_byol/tuningview/, were never
   archived, so this one is kept ACTIVE, not skipped, with a note added
   explaining why), tests/test_production_nested_seed2_v1_split_and_test_access.py
   (HEADS_JOB path updated to jobs/_archive/; SUPERVISED_JOB untouched,
   still live at its original path). Full suite re-run after all edits:
   367 passed, 50 skipped, same 2 pre-existing unrelated collection
   errors (test_class_weights.py, test_ijepa_mask_sampler.py) as always.

b. notebooks/classification_nested.ipynb executed for real for the first
   time (`jupyter nbconvert --to notebook --execute --inplace`) -- all 61
   cells ran with ZERO error cells, including Section 6 (ROC/PR/
   calibration), which stage 14/15's notes predicted would raise on the
   old v2 path if run -- it did NOT raise; it produced all three PDFs
   (roc_sw_sweep.pdf, pr_sw_sweep.pdf, calibration_sw_sweep.pdf) cleanly,
   with only a handful of benign "Mean of empty slice" RuntimeWarnings in
   the calibration cell (some (sw, class) combination had no probability
   mass in some confidence bin for some fold -- did not crash or produce
   a wrong-looking plot, not investigated further since it was explicitly
   out of scope). Sections 3/4/5's stage-14 patches (input_comparison.csv
   path + task/sw/f filter, encoder-only Section-4 filter, _v2_lookup
   comparison-string + task-column fix, Section-5 nested-layout path
   resolution) all worked end-to-end against real data on the first try --
   no further fixes needed.

c. Main results, read directly from outputs/final_classifiers/summary/
   {means,paired,input_comparison}.csv (217 (task,model,input,sw,f) mean
   rows; "task" in {fractions, fri_vs_frii, multilabel, wsup} -- fractions
   and wsup share identical f=1 rows by construction, wsup's extra rows
   are its KNN/RF appendix and a wider sw sweep at f=1 only):

   Per-task test Macro F1 (mean ± std, n=5 folds) at sw=0, f=1, vs Supervised:
     Supervised:    fractions/wsup 0.690±0.036 | fri_vs_frii 0.843±0.017
                    | multilabel 0.639±0.010
     Linear (enc):  0.702±0.033 | 0.830±0.013 | 0.623±0.021
     Linear (proj): 0.690±0.036 | 0.835±0.010 | 0.604±0.015
     MLP1 (enc):    0.703±0.024 | 0.830±0.019 | 0.611±0.023
     MLP1 (proj):   0.711±0.032 | 0.844±0.008 | 0.609±0.026
     MLP2 (enc):    0.714±0.032 | 0.834±0.011 | 0.617±0.017
     MLP2 (proj):   0.698±0.021 | 0.834±0.011 | 0.607±0.012
     KNN (enc/proj, wsup only):  0.663±0.027 / 0.667±0.020
     RF  (enc/proj, wsup only):  0.601±0.033 / 0.609±0.048
   Paired vs Supervised at sw=0/f=1 (Wilcoxon p, n=5): every head group
   (Linear/MLP1/MLP2 x encoder/projection) is statistically indistinguishable
   from Supervised in all 4 tasks (all p >= 0.12, most p > 0.3). The ONLY
   significant difference at sw=0 is RF (appendix-only, wsup task):
   RF-encoder -0.089 vs Supervised, p=0.031 (5/5 folds worse); RF-projection
   -0.081, p=0.087 (not quite significant) -- RF is consistently the
   weakest group, never beats Supervised, KNN/Linear/MLP1/MLP2 all roughly
   tie it.

   sw effect at f=1 for the Linear probe (sw vs sw=0, Wilcoxon p, n=5),
   across all 4 tasks: mostly NOT significant and inconsistent in sign.
   Two genuine hits: fri_vs_frii encoder sw=0.1 vs sw=0, +0.0154, p=0.026,
   5/5 folds improved; multilabel projection sw=0.05 vs sw=0, +0.0183,
   p=0.0014, 5/5 folds improved. Two genuine (mild) harms: fractions/wsup
   encoder sw=0.5 vs sw=0, -0.027, p=0.040, 0/5 folds improved; multilabel
   encoder sw=1 vs sw=0, -0.011, p=0.048, 0/5 folds improved. Everything
   else (including every sw=10 comparison) is non-significant. Net
   picture: a small sw (0.05-0.1) sometimes gives a small, task-dependent
   boost; sw>=0.5 never helps and sometimes hurts -- consistent with the
   collapse-risk story already established in stages 6/10/11, just mostly
   too small an effect to clear significance at n=5 folds. (Aside, not
   asked for but notable: RF-encoder's OWN sw=0.1-vs-sw=0 effect, wsup
   task, is the single strongest sw effect in the whole paired table:
   +0.030, p=0.00067, 5/5 folds -- RF benefits far more from sw than any
   head group does, even though it never catches Supervised in absolute
   terms.)

   Encoder vs projection at sw=0/f=1 (from input_comparison.csv's "paired"
   rows, Wilcoxon p, n=5): NO significant difference anywhere -- every
   one of the 13 (task, model) pairs checked (Linear/MLP1/MLP2 x all 4
   tasks, plus KNN/RF for wsup) has p >= 0.19, most p > 0.4. Clean null
   result, consistent across the whole production grid.

   Flagged as odd, investigated, judged NOT a bug:
     - 19/1085 (1.7%) production test_metrics.json files have an exact
       0.0 per-class F1. ALL 19 are in the "fractions" task at f in
       {0.05, 0.1} (the smallest label budgets), ALL are MLP1 or MLP2
       (never Linear probe, never KNN/RF/Supervised), and the zeroed
       class is almost always "Spirals" (idx 3) or occasionally "Relaxed
       doubles" (idx 4) -- the two rarest classes in this label set.
       Reads as a genuine small-sample effect (too few labelled rare-class
       examples at f<=0.1 for the higher-capacity MLP heads to ever
       predict them) rather than a wiring bug -- Linear probe's lower
       capacity avoids this failure mode entirely at the same f, and it
       never appears at f>=0.25 or in any other task.
     - No single-fold outlier within any of the 217 (task,model,input,
       sw,f) cells (checked |z|>2.2 of each fold's test_macro_f1 against
       its own cell's 5-fold mean/std -- zero hits). Fold-level means
       ARE mildly uneven across cells (fold 2 runs ~0.03-0.05 lower than
       the best fold in every one of the 4 tasks, folds 1/4 tend
       highest) -- a consistent, mild difficulty-of-split effect, not an
       outlier/broken fold.

17. Paired-stats refinement in summarise_production_seed2.py's nested path
    (2026-12-09)
--------------------------------------------------------------------------
Two rounds, same session. Round 1 (later partly reverted -- see round 2):
added a f-specific Nadeau-Bengio n_train/n_test (_mean_n_train_test_final()
read train_final_idx_f{f}.npy per comparison instead of the v2 path's
fixed full-pool train_idx.npy) plus a Holm (1979) correction
(suplat.eval.paired_stats.holm_correction(), new) applied per family
across EVERY row (all metrics, all sw) in each of
write_paired_csv_nested()'s two loops and write_input_comparison_csv_nested()'s
paired rows.

Round 2 (user review caught two real mistakes in round 1):
  a. The f-specific n_train was WRONG, not an improvement: the NB
     correction term 1/k + n_test/n_train models fold-to-fold TRAINING-SET
     OVERLAP from the fixed outer k-way partition, which doesn't change
     when a label fraction subsamples within a fold -- it's a constant
     1/(k-1) for a plain k-fold split, not something to re-derive per f.
     _mean_n_train_test_final() REVERTED to the constant (k-1, 1) =
     (4.0, 1.0) for k=5, i.e. correction = 1/5 + 1/4 = 0.45, for every
     comparison regardless of f. (No longer needs persist_dir/f
     arguments -- call sites updated.)
  b. Holm pools were wrong-sized (858/1152 rows instead of the expected
     tasks x groups x f formula) because they pooled ALL 6 metrics
     (Macro F1 + 5 per-class F1) AND, for heads_vs_supervised, every sw
     value (not just sw=0) together. Fixed: each row now also carries
     "sw"/"f" fields (not just parsed from the comparison string) so the
     Holm pool can filter precisely -- heads_vs_supervised restricted to
     metric=="Macro F1" AND sw==0.0 (52 rows); sw_vs_sw0 restricted to
     metric=="Macro F1" only, already sw>0-only by construction (158
     rows); encoder_vs_projection (input_comparison.csv) restricted to
     sw==0.0 AND f==1.0 (14 rows, correcting an earlier casual count of
     13). Rows outside a family's pool are NOT deleted (paired.csv/
     input_comparison.csv keep every row, including per-class-F1 and
     sw>0-vs-Supervised) -- they just get no p_holm (blank/NaN), with
     "family" still recorded for traceability.
Also added (round 1, survived unchanged): a CI-brackets-mean-diff
property test (paired_comparison()'s ci_lo/ci_hi is mean_diff +/-
t_crit*se, t_crit>0 by construction, so this can never fail for
computable se -- verified 0 violations across the real paired.csv (2010
rows) and input_comparison.csv (105 rows) regardless).
Tests: tests/test_paired_stats.py (new, 16 tests: NB-correction hand-
computation, n_train sensitivity, CI-brackets-mean property, 8 holm_correction
tests) + 3 new/revised tests in tests/test_summarise_production_seed2_nested.py
(Holm-pool-matches-manual-holm_correction, n_train-is-constant-not-f-
specific, Holm restriction is real not vacuous). Full suite: 386 passed,
50 skipped (same 2 pre-existing unrelated failures) after round 2.
Re-ran the real script (`PERSIST_DIR=... python scripts/summarise_production_seed2.py
--prod-dir production_nested_seed2_pbn --layout nested`, CPU-only, no job
submitted) after each round to regenerate paired.csv/input_comparison.csv
for real and report the corrected tables to the user.

18. outputs/ cleanup: symlink removal + v2 retirement (2026-12-09)
------------------------------------------------------------------
Done as an explicit DRY_RUN-first exercise (user asked for a report
before any deletion); see outputs/README.md for the user-facing summary
-- this section is the narrative/decision log.

a. Repointed every live (non-comment, non-`_archive/`) reference to the
   5 backward-compat symlinks the 2026-12-08 reorg left behind
   (`hyperparameter_tuning_nested_seed2`, `grids_nested_seed2`,
   `grids_nested_seed2_pbn`, `byol_runs_nested_v1`,
   `production_nested_seed2_pbn`) across scripts/jobs/tests, THEN removed
   the symlinks. Found and fixed two real pre-existing bugs along the
   way (both predate this session, from the 2026-12-08 reorg itself):
     - jobs/sbatch_prod_supervised_nested_seed2_v1.sh's selection-file
       lookup was one directory level too shallow
       (grid_classifiers/selection_Supervised_fold<i>.json instead of
       grid_classifiers/selection/selection_Supervised_fold<i>.json) --
       fixed, then the whole script was archived anyway (see (b)).
     - train_head.py/train_knn_rf.py/train_supervised.py's
       ALLOWED_OUTPUT_SUBDIRS still listed "grids_nested_seed2" after
       "grid_classifiers" (its replacement) was already present --
       removed the stale entry, repointed 3 tests' fixture dir names.
   `tests/test_nested_reorg_paths_resolve.py` rewritten: asserts the new
   top-level names are real directories AND the 5 old names no longer
   exist (previously asserted the old names resolved as symlinks).

b. Archived as "dead/historical, not worth fixing further" rather than
   repointed-and-kept-live (moved to scripts/_archive/ or jobs/_archive/,
   flat, same convention as the non-pbn nested jobs archived in stage
   16): scripts/list_preciseBN_backbones.py, scripts/compare_sw0_retrain_nested_seed2_v1.py,
   jobs/sbatch_prod_supervised_nested_seed2_v1.sh (its own PROD_DIR still
   points at the long-archived non-pbn `production_nested_seed2` tree --
   not fixed, Supervised production is already complete via
   reuse_supervised_pbn.py, this job is vestigial), 4 extract/hpsweep job
   scripts whose sweep-tree data was archived in the 2026-12-08 reorg
   (sbatch_extract_nested_seed2.sh, sbatch_extract_nested_seed2_v1_aug.sh,
   sbatch_extract_nested_v1_lrstep_sw0_fractions.sh,
   sbatch_hpsweep_nested_seed2.sh), sbatch_fix_nested_v1_sw0_aug_rows.sh
   (a completed one-time fix for a now-archived tree), and two files
   extended into this batch by direct-dependency reasoning (not
   originally flagged, found while archiving list_preciseBN_backbones.py):
   jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh
   (its SOLE purpose is indexing into list_preciseBN_backbones.py;
   recalibration of all 95 backbones already completed) and
   jobs/submit_pbn_chain.sh (the one-time orchestrator for the whole
   precise-BN chain, also already fully run).
   IMPORTANT near-miss: scripts/hyperparameter_sweep/score_nested_seed2.py
   was ALSO flagged dead by the same reasoning (32-config sweep data
   archived) and briefly moved to scripts/_archive/ -- then REVERTED
   when it turned out select_v1_nested_seed2.py (still live, NOT
   archived) does `from score_nested_seed2 import TIE_TOLERANCE,
   REUSED_RUN_NAME, all_configs` as a same-directory sibling import.
   score_nested_seed2.py's OWN CLI is dead (sweep data archived) but its
   ROLE AS A PYTHON MODULE is still load-bearing -- stayed in
   scripts/hyperparameter_sweep/. Lesson: before archiving a "dead" CLI
   script, grep for `from <module> import` / `import <module>` elsewhere
   in scripts/, not just for its own CLI invocations.

   Tests for archived files: fixed sys.path/SCRIPT-path references in
   tests/test_list_preciseBN_backbones.py and tests/test_nested_byol_sweep.py
   (kept ACTIVE -- DRY_RUN/synthetic-fixture tests that still pass fine
   against the relocated files). tests/test_production_nested_seed2_v1_split_and_test_access.py
   was SPLIT rather than moved wholesale: its job-script-only tests moved
   to tests/_archive/ (both subject job scripts now archived), but its
   two scripts/train_head.py-/train_supervised.py-targeting AST checks
   (test_training_script_only_loads_test_files_after_eval_test_guard,
   test_training_script_eval_test_guard_exists_exactly_twice) are about
   those LIVE scripts directly, independent of either job script --
   split into a new tests/test_training_scripts_eval_test_guard.py that
   stays active. tests/test_grid_heads_nested_seed2_dry_run.py and
   tests/test_grid_heads_nested_seed2_v1_dry_run.py (the latter already
   kept active in stage 16 after its script moved) were ALSO moved
   wholesale to tests/_archive/ this round -- the real reason: the
   latter's DRY_RUN invocation of its (already-archived)
   sbatch_grid_heads_nested_seed2_v1.sh does an unconditional `mkdir -p`
   of outputs/grids_nested_seed2/heads_v1/ even under DRY_RUN=1, which
   kept RECREATING that top-level name as real (empty) litter every time
   the suite ran -- directly fighting the new "old name must not exist"
   assertion in test_nested_reorg_paths_resolve.py. Retiring (not just
   relocating) the test that exercises that script stops the litter at
   the source. `tests/_archive/` is excluded from pytest collection via
   `[tool.pytest.ini_options] norecursedirs` in pyproject.toml (new
   section -- no pytest config existed before this).

c. v2 retirement, narrowed from "archive v2 + remove byol_runs" to "archive
   only grids_seed1_v2/production_seed2_v2/notebook_v2" after the user
   flagged that removing the byol_runs symlink would ALSO break the
   (out-of-scope) cv5/seed1 pipelines, which are not part of v2 and were
   not asked to be touched. Verified before archiving:
     - grid_byol/tuningview/ is self-contained for nested's own needs
       (outputs/README.md already documented folds 1/2/4 as COPIED from
       outputs/byol_runs/ during the 2026-12-08 reorg) -- confirmed via
       grep that every LIVE nested job script's "outputs/byol_runs"
       mentions are comments describing the PRE-reorg scattered state
       ("instead of split across outputs/byol_runs/ ... no
       PROD_BACKBONE_DIR special case needed any more"), never a live
       path construction. The ONE live exception:
       notebooks/classification_nested.ipynb's own Sections 1-2 (UMAP/
       clustering/KNN-gallery/nDCG, inherited verbatim from
       classification_v2.ipynb) read outputs/byol_runs/ directly for a
       single reference checkpoint -- unrelated to the nested-CV
       production comparison in Sections 3-5, but a real reason
       outputs/byol_runs can't be removed without also fixing those
       sections. This is exactly why the user's "keep byol_runs
       untouched for now" call was the right one.
     - Grepped for non-v2 readers of grids_seed1_v2/production_seed2_v2/
       notebook_v2: every hit outside notebooks/classification_v2.ipynb
       was either markdown PROSE in classification_nested.ipynb
       (describing what the original v2 cell did, for context -- that
       notebook's one CODE-cell mention of notebook_v2 explicitly says
       it "never writes into outputs/notebook_v2/") or an
       ALLOWED_OUTPUT_SUBDIRS write-permission list entry in
       train_head.py/train_knn_rf.py/train_supervised.py (not touched --
       same harmless-stale category "production_nested_seed2" was
       already left in). Zero real read dependencies outside v2 itself.
   Archived alongside the 3 data dirs: scripts/backfill_checkpoints_v2.py,
   noise_robustness_v2.py, plot_encoder_vs_projection.py (NOT the
   `_nested` sibling), plot_forest_seed2.py (NOT the `_nested` sibling),
   reuse_seed1_runs.py, plus 13 job scripts (every jobs/*v2*.sh,
   sbatch_backfill_smoke_fold0.sh, sbatch_reuse_seed1_runs.sh). NOT
   archived: scripts/summarise_grid_seed1.py (general, --grid-dir
   parameterized, still serves plain grids_seed1/grids_seed1_test by
   default) and scripts/summarise_production_seed2.py (general,
   --layout-parameterized -- only its DEFAULT --layout v2 invocation,
   never used by anything live, is now broken). No test referenced any
   of the 18 archived files directly (checked).
   Tar + verify (source file count == `tar -tf` count) + remove, same
   procedure as every prior archiving round:
     grids_seed1_v2.tar      19 files  (mostly a pre-existing internal
                                         runs.tar from the 2026-12-06
                                         quota-cleanup round, already
                                         inside grids_seed1_v2/ itself)
     production_seed2_v2.tar 3588 files
     notebook_v2.tar         40 files
   Full suite after everything in this stage: 352 passed, 40 skipped
   (same 2 pre-existing unrelated failures) -- fewer than stage 17's 386/50
   because 5 whole test files moved to tests/_archive/ (no longer
   collected) and 1 new file (test_training_scripts_eval_test_guard.py,
   4 tests) was added.

d. Documented but NOT moved (as instructed, at the time): `outputs/notebook_nested_pbn/`
   (classification_nested.ipynb's own figure-output dir, the nested
   analogue of the now-retired notebook_v2/), `outputs/tables/` (a small
   paper-tables dir written by notebooks/data_exploration.ipynb, unrelated
   to this pipeline), and `../results/` (repo ROOT, not under outputs/ --
   scripts/label_cooccurrence_analysis.py + scripts/label_groups_analysis.py,
   a separate label-quality research question, unrelated to BYOL/
   classification). See (e) below -- the user asked for two of these three
   to actually be consolidated in a same-session follow-up.

e. Follow-up (2026-12-09, same session): consolidated `../results/` +
   `outputs/tables/` into one new outputs/dataset_analysis/ (user's
   "fewer sibling directories per level" rule -- group dataset/latent-
   space analyses under one folder rather than scattered top-level dirs).
   label_cooccurrence/ and label_groups/ moved in (plain `mv`, not
   tar+verify -- small enough, no risk calculus needed the way the big
   v2 data dirs did), label_counts.tex moved in as a loose file (no
   nested "tables/" subdir -- would violate the same rule for one file).
   Both now-empty source dirs (outputs/tables/, repo-root results/)
   removed. Repointed: scripts/label_cooccurrence_analysis.py's and
   scripts/label_groups_analysis.py's --out-dir defaults + docstrings;
   notebooks/data_exploration.ipynb's two `_tables_dir`/`_sib_tex_path`
   cells (14MB file, same too-large-for-Read/NotebookEdit situation as
   classification.ipynb -- patched via direct line-indexed
   readlines()/writelines() on the 2 confirmed-exact lines, never
   json.load+dump the whole file; verified json.load still parses after
   and git diff --stat showed exactly 2 lines changed). grep confirmed
   no other script/job/notebook referenced either old path. No tests
   referenced any of these paths (checked before moving).

   Traced results/'s own data provenance (user's explicit question):
   NEITHER v2 nor nested. label_cooccurrence_analysis.py touches no
   embeddings at all (pure catalogue/label-annotation analysis).
   label_groups_analysis.py's latent-space check has its own hardcoded
   BYOL_RUN_NAME="pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1" /
   BYOL_DATA_SEED=2 / BYOL_TRAINING_SEED=2, reading
   outputs/byol_runs/<that name>/data_seed_2/training_seed_2/ directly --
   the SAME single canonical production checkpoint classification_nested.ipynb's
   own Section 1-2 and the (now archived) classification_v2.ipynb both
   independently read for the identical reason. It predates and is
   independent of BOTH the v2 and nested pipelines' own downstream
   CLASSIFIER result trees (production_seed2_v2/, final_classifiers/) --
   those are irrelevant to this script, it only ever needed the raw BYOL
   backbone.

   Also archived this round (user's conditional "if notebook_v2 is
   v2-only, include it in the v2 archive as planned" -- referring to the
   NOTEBOOK FILE notebooks/classification_v2.ipynb, not the already-
   archived outputs/notebook_v2/ output dir, which is a different thing
   with a confusingly-similar name): notebooks/classification_v2.ipynb
   moved to a new notebooks/_archive/ (first archive dir under
   notebooks/). Decision: inspected its cell structure (60 cells, never
   read the 300KB+ file whole) -- Sections 0-2 are a verbatim duplicate
   of classification_nested.ipynb's own Sections 0-2 (literally true:
   classification_nested.ipynb IS a copy of this file, stage 12's prep
   work), Sections 3-8 are explicitly "(v2)"-labelled and already
   non-functional (stage 18 archived their data). So nothing of value
   survives only in this file. Confirmed zero real (non-comment)
   references to the notebook FILE anywhere in scripts/jobs/src/tests
   before moving.

   Full suite after this follow-up: 352 passed, 40 skipped, unchanged
   from stage 18's own count (nothing these moves touched was under
   test).

Note: stage 17's "PERSIST_DIR=... --prod-dir production_nested_seed2_pbn"
CLI example predates stage 18's symlink removal -- that exact symlink
name no longer resolves; use --prod-dir final_classifiers (or the
now-sole canonical name) if reproducing that command.

19. classification_nested.ipynb Sections 1-2 + label_groups_analysis.py
    repointed from outputs/byol_runs to final_byol/byol_preciseBN (2026-12-09)
-------------------------------------------------------------------------------
Both previously read the single, non-nested production checkpoint
directly from outputs/byol_runs/ (the notebook's Sections 1-2 --
UMAP/clustering/KNN-gallery/nDCG visualization of "the reference
checkpoint" -- and label_groups_analysis.py's Step-5 BYOL latent-space
check). Neither is part of the nested-CV PRODUCTION comparison itself
(that's Sections 3-5 / outputs/final_classifiers), but both needed a
*specific* backbone+fold to anchor on, which outputs/byol_runs doesn't
have an equivalent of any more (it's cv5/seed1-only now).

Anchor chosen, after discovering a real ambiguity and asking the user:
pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1, fold 1 (cross_val_1), embeddings
from data/byol_preciseBN/ (not data/byol/). NOT fold 0: final_byol only
keeps a fold's own v1-selected config, and fold 0 selected
pd128_qext_v1_wd1e-3_lrstep instead (same for fold 3) -- lrconst only has
cross_val_1/2/4 under outputs/final_byol/byol_runs/. User chose "switch
to fold 1, keep lrconst" over "use fold 0's own lrstep config" to
preserve the exact backbone identity the old single reference checkpoint
and label_groups_analysis.py's BYOL_RUN_NAME both already pointed at.

classification_nested.ipynb: 16 cells touched (2, 9, 12, 13, 14, 16, 17,
20, 22, 26, 28, 29, 30, 34, 35, 37) -- every `"byol"` embeddings-subdir
reference -> `"byol_preciseBN"`, every hardcoded `cross_val_0` -> `cross_val_1`
(cells 9/12/16/17/22/28/29/30/34), OUTPUTS_ROOT's parent-count +1 (5
`.parent`s, not 4 -- final_byol/ adds a nesting level outputs/byol_runs/
never had) with RUN_GLOB_BASE/BYOL_RUNS_ROOT/_knn_run_dir gaining an
explicit "final_byol" path segment to compensate (cell 12/28/34), CONFIG's
checkpoint+byol_runs_dir updated (cell 2). Drive-by fix: cell 13's
`OUTPUTS_ROOT / "tables"` -> `"dataset_analysis"` (stage 18's own
results/+tables/ consolidation had left this one reference stale).

Real bug found and fixed, not just a rename: cell 35's cross-fold nDCG
pull had a hard `assert len(_d) == 5` per sw value (every fold must be
present) -- correct for the OLD uniform-backbone structure, but WRONG
now (lrconst genuinely only has 3 of 5 folds) -- would have crashed on
first execution post-repoint. Fixed to `== 3` with an updated comment
explaining why. Checked every OTHER cross-fold loop (cells 20/26, and
label_groups_analysis.py's own Step-5) for the same risk: both already
use a graceful `if not path.exists(): print WARNING; continue` pattern
(no hard assert), so they silently (and correctly) degrade to a 3-fold
(not 5-fold) average/coverage with no code change needed beyond the
byol_preciseBN subdir rename -- confirmed by reading each one's loop
body, not assumed.

14MB notebook file (over Read/NotebookEdit's limit, same situation as
classification.ipynb's own memory note) -- every edit applied via
readlines()-index-replace-writelines() on the exact raw JSON line
(verified via `sed`/`cat -n` immediately before each apply, OLD-content
asserted before writing), never json.load+dump of the whole file. One
process lesson learned the hard way: when a batch script's assertion
fails partway through, EARLIER apply() calls in that SAME script run are
ALSO lost (the exception fires before the final `writelines()`) -- lost
cell 2's `BYOL_RUNS_ROOT` fix this way once, caught by a post-hoc
comprehensive re-grep across all 16 cells (checked for any remaining
bare outputs/byol_runs, literal cross_val_0, or bare "byol" subdir --
this is what caught the dropped edit). Validated after every batch: JSON
still loads, and (final pass) every touched cell's source still
ast.parse()s as valid Python. Not executed (nbconvert), per instruction.

label_groups_analysis.py: BYOL_RUN_NAME/BYOL_DATA_SEED/BYOL_TRAINING_SEED
(module constants) -> DEFAULT_BYOL_RUN_NAME/etc. + new --byol-run-name/
--byol-data-seed/--byol-training-seed CLI args (same default values,
pointed at final_byol); "byol" -> "byol_preciseBN"; added a comment at
its own existence-check WARNING explaining the now-expected 2/5-fold gap.
scripts/cross_label_transfer_analysis.py has its own SW0_RUN_BASE
constant using the SAME outputs/byol_runs convention (referenced in
label_groups_analysis.py's own old comment) -- NOT touched, out of
today's explicit scope, but the same repoint would likely apply there
too if that script is ever revisited.

grep confirmation (requirement: nothing live should read outputs/byol_runs
after this): within the NESTED pipeline + today's two repointed files,
confirmed clean -- every remaining `outputs/byol_runs` hit in scripts/jobs/
tests/notebooks is either (a) a substring false-positive on a DIFFERENT,
already-archived name (`outputs/byol_runs_nested/`), (b) prose/comments
describing the PRE-consolidation history (several nested job scripts'
own headers explain why they moved OFF outputs/byol_runs), or (c)
classification_nested.ipynb's Section 7 (explicitly "not ported"/legacy,
never executed, out of scope). outputs/byol_runs ITSELF remains very much
alive, by design: cv5/seed1 (dozens of scripts/jobs) still read it live,
deliberately out of scope this round (same "keep untouched" decision as
stage 18) -- the symlink cannot be removed, only the NESTED-side
dependency on it has been eliminated.

Full suite: 352 passed, 40 skipped (same 2 pre-existing unrelated
failures) -- unchanged, since no test exercises either touched file.

20. Per-fold own-backbone for notebook cross-fold stats; Holm dedup; pooled
    post hoc test (2026-12-09, same-session follow-up to stage 19)
---------------------------------------------------------------------------
a. classification_nested.ipynb: stage 19's fold-1/lrconst anchor is correct
   for SINGLE-BACKBONE figures (UMAP, clustering -- "which one checkpoint
   do we visualize" has no other sensible answer), but WRONG for any cell
   computing a genuine cross-fold statistic (cells 20/26's pairwise-
   distance/clustering-quality sw sweeps, cell 35's nDCG compact pull) --
   those must average over all 5 REAL outer folds, each using ITS OWN
   v1-selected config (lrconst for 1/2/4, lrstep for 0/3), not force all 5
   onto lrconst (which only has 3). Fixed by adding `per_fold_run_dir`
   (new code appended to the END of cell 14, not a new cell -- keeps cell
   indices stable) that reads each fold's own selected_config from
   grid_byol/selection/selection_v1_fold<i>.json and globs that CONFIG's
   own sw-variant dirs under final_byol/byol_runs/ (reusing the same glob+
   regex technique cell 14 already uses for the anchor, rather than hand-
   formatting sw floats, which has real formatting quirks -- sw=0.0 is
   "sw0.0" but sw=1.0 is "sw1", not "sw1.0"). Verified directly against
   the real filesystem before wiring it in: 30/30 (5 folds x 6 sw) pairs
   resolve, each to the CORRECT per-fold config's own cross_val_<fold>.
   Cells 20/26 rewired to use per_fold_run_dir instead of the anchor +
   cross_val_{_k}; cell 35's 3-level nested loop (family dirs -> seed dirs
   -> fold dirs) collapsed to a single loop over per_fold_run_dir.items()
   (per_fold_run_dir already resolves straight to the right cross_val dir,
   no re-derivation needed). Restored cell 35's hard assert back to
   `== 5` (both the one it already had, and the diagnostic print loop
   underneath it, and every "fold 0"/"cross_val_0" stale comment left
   over from stage 19's own edits -- a thorough re-grep across ALL 61
   cells found and fixed every remaining stale reference, not just the
   ones in the 3 cells directly asked about). Every touched cell
   ast.parse()s cleanly; 61 cells total, unchanged (all edits were
   in-place content changes to existing cells' source arrays, not new
   cell objects -- avoids the index-shifting risk of actually inserting
   a new cell). Not executed yet -- see (d).

b. scripts/summarise_production_seed2.py's write_paired_csv_nested():
   sw_vs_sw0 Holm pool was double-counting -- task="fractions" at f=1 is
   the SAME underlying run as task="wsup" at f=1 (literally identical
   data, just filed under two task names), so every (model, input, sw>0)
   hypothesis at f=1 was being counted twice. Fixed: pool now excludes
   task=="fractions" rows at f==1.0 (kept wsup's own f=1 rows, since wsup
   has no OTHER f value and is therefore the non-duplicated carrier).
   Rows themselves are NOT deleted from paired.csv, same "exclude from
   pool, keep the row" philosophy as every other Holm exclusion already
   in this function -- fractions/f=1 rows just get no p_holm. New family
   sizes: heads_vs_supervised unchanged at 52; sw_vs_sw0 158 -> 146
   (exactly the 12 removed rows = 6 groups
   (Linear/MLP1/MLP2 x 2 inputs) x 2 sw>0 values (0.05, 0.1) at f=1,
   confirmed by direct count). encoder_vs_projection unchanged at 14.

c. New scripts/summarise_production_seed2.py's write_pooled_tests_csv()
   -> summary/pooled_tests.csv (2 rows), wired into main_nested(). TWO
   EXPLORATORY, POST HOC tests -- NOT part of either Holm family above,
   NOT Holm-corrected, NOT pre-registered; the decision to pool exactly
   these axes (heads x inputs x {wsup,fri_vs_frii,multilabel}, task=
   fractions excluded for the same duplicate-of-wsup reason as (b)) was
   made AFTER seeing the per-cell results in earlier turns, not planned
   before data collection -- flag this prominently in any writeup that
   cites either number. Mechanism: average PER FOLD FIRST (over 3 heads x
   2 inputs x 3 tasks = 18 raw values per fold), THEN run ONE Nadeau-
   Bengio test on the resulting 5 fold-level pooled values -- a
   genuinely different (coarser, single-hypothesis, much higher-powered)
   test than re-aggregating paired.csv's existing per-cell rows. Correctly
   handles Supervised's own "wsup has no task of its own" quirk (its f=1
   cell lives under task="fractions") via the same `_pooled_sup_task()`
   redirect write_paired_csv_nested() already uses. Real result (1085/1085
   production, re-run for real): sw=0.1 vs sw=0 pooled mean_diff=+0.0087,
   5/5 folds positive, p=0.016 (significant, uncorrected -- this is a
   single post hoc test, not part of either Holm family, so "uncorrected"
   is also its final reported p, nothing further to correct against);
   heads (sw=0) vs Supervised pooled mean_diff=-0.0077, p=0.457 (not
   significant). New test: test_pooled_tests_csv_two_rows_and_diffs_match_manual_pooling
   (recomputes the per-fold pooling independently from loaded rows, checks
   it matches the function's own "diffs" output exactly, not just "2 rows
   exist"). Full suite: 354 passed, 40 skipped (+2 from the new pooled-
   tests + fractions-exclusion tests).

d. Re-ran the real script TWICE this round and hit the exact trap stage
   18's own note warned about: `--prod-dir production_nested_seed2_pbn`
   (the old symlink name) no longer resolves since stage 18 removed that
   symlink -- the script's own `prod_root.mkdir(parents=True, exist_ok=True)`
   silently created a NEW, empty top-level dir with that name instead of
   erroring, giving a confusing "0/1085 complete" rather than a clear
   "not found". Caught it, removed the empty accidental directory (rmdir,
   not rm -rf -- confirmed genuinely empty first), re-ran with
   `--prod-dir final_classifiers` (the real, current name) both times.
   classification_nested.ipynb itself was NOT re-executed this round --
   still pending, see next steps.

21. classification_nested.ipynb Sections 7/8 ported (Phase 1 gap-check +
    Phase 2 port, 2026-12-10)
-------------------------------------------------------------------------------
Phase 1 (report only, no edits) checked what classification.ipynb's Section
7 (label fraction + hyperparameter sweep) and Section 8 (noise robustness)
need, against what the nested pipeline (final_byol/final_classifiers/
grid_byol/grid_classifiers) actually has:

a. 7.1/7.2 variant A (BYOL pretrained at f, matched backbone+classifier):
   FULL DATA ALREADY EXISTS, no new job needed. final_byol/byol_runs/ has
   every fold's own v1-selected config retrained at sw in {0, 0.05, 0.1} x
   f in {0.05, 0.1, 0.25, 0.5, 1} (plus sw in {0.5, 1, 10} @ f=1) -- stage
   6's "13 (sw,f) pairs x 5 folds" plus the reused sw=0 backbones = 18
   points/fold, all present on disk (verified against the real directory
   tree, lrconst: folds 1/2/4, lrstep: folds 0/3). final_classifiers/
   summary/{long,means,paired}.csv already carry the matched-fraction
   classifier results against those exact backbones under task="fractions"
   (confirmed f-matched via summarise_production_seed2.py's own comment at
   line ~397 plus a direct config.json run_dir cross-check) -- this was the
   KEY finding that overturned the OLD (stale) placeholder cells' claim
   that nested had no matched-fraction variant at all.

b. 7.1/7.2 variant B (backbone fixed at f=1, classifier-only fraction
   sweep): confirmed genuinely MISSING, no nested equivalent -- the
   original read this from the legacy, non-nested outputs/classifiers/
   finetuned_frac_cv5/. User chose NOT to build this in Phase 2 (would need
   a new classifier-only job; cheap since the f=1 backbone embeddings and
   the per-fold fraction-label index files under outputs/data_splits/2/
   cross_val_<k>/ already exist -- no BYOL retraining needed -- but out of
   scope for this round).

c. 7.3 heatmap: NOT buildable from grid_byol (its tuningview/selection hold
   the sw=0 ARCHITECTURE-selection grid -- pd/aug/wd/lr-schedule/VICReg
   axes, single f=1 point -- wrong axes entirely for an f x sw heatmap).
   IS buildable from the SAME final_classifiers summary data as (a) --
   task="fractions" (sw 0/0.05/0.1 x f 0.05-1) union task="wsup" (sw
   0/0.05/0.1/0.5/1/10 @ f=1) -- but only for Linear/MLP1/MLP2: RF/KNN were
   never swept across fractions (final_classifiers/fractions/ has no
   RF_*/KNN_* family, only wsup/ at f=1), so a heatmap cell including them
   would be mostly blank. User chose Linear/MLP1/MLP2 only.

d. Section 8: scripts/noise_robustness_nested.py ALREADY EXISTED (517
   lines, written in an earlier session) but its own docstring said "no
   checkpoints exist yet" -- confirmed STALE: outputs/final_classifiers/
   {wsup,fractions}/*/.../cross_val_<k>/model.pt checkpoints now exist
   (scripts/backfill_checkpoints_nested.py has run). No sbatch job existed
   for it. User chose to have one written.

Phase 2 (after user's go: variant A port + 7.3 heatmap [Linear/MLP1/MLP2
only] + Section 8 job):

e. jobs/sbatch_noise_robustness_nested_pbn.sh (NEW, --array=0-4, one fold
   per task, image+feature noise, resumable via a bash-level skip check
   since the python script itself has none) + jobs/
   sbatch_noise_robustness_nested_pbn_merge.sh (NEW, single task,
   --merge). No --minimal-outputs (that flag only exists on train_head.py/
   train_knn_rf.py -- this is a pure evaluation script, not a trainer).
   Both verified with DRY_RUN=1 locally (echoes the correct `python
   scripts/noise_robustness_nested.py --fold <k>` / `--merge` command,
   does not touch disk) -- NEITHER SUBMITTED. Log dir outputs/logs/
   nested_v1/noise_robustness_pbn/ created (mkdir -p, not a job) per
   CLAUDE.md's logging rule.

f. tests/test_pbn_job_out_dirs_allowed.py's GRID_DIR=/PROD_DIR= guard
   (added in an earlier session to catch prod_heads/prod_knn_rf's
   allowed_roots whitelist bug) globs ALL jobs/*_pbn.sh scripts and
   demanded every one have a GRID_DIR=/PROD_DIR= assignment -- the new
   noise_robustness job doesn't call train_head.py/train_knn_rf.py/
   train_supervised.py at all (no --out-dir whitelist to violate), but its
   header comment MENTIONS train_head.py/train_knn_rf.py in prose
   (explaining the missing --minimal-outputs flag), which was enough to
   make the test's own glob+assert fail for the wrong reason. Fixed by
   narrowing the test's parametrize list to only scripts that actually
   INVOKE (`python scripts/train_head.py` etc., not just mention) one of
   the three guarded training scripts -- a real scope fix to the test, not
   a workaround (test_found_at_least_one_pbn_job_script still globs every
   *_pbn.sh, unchanged). Full suite back to the stage-20 baseline: 354
   passed, 40 skipped (same 2 pre-existing unrelated collection errors).

g. classification_nested.ipynb: cells 63/64 (the two "pending v2 runs"
   placeholder markdown cells) replaced with 12 cells (5 markdown + 7
   code): Section 7 header + 7.1 (label-fraction curve, Linear probe/MLP1/
   MLP2 + Supervised, reading _v2_long/_v2_means already loaded in Section
   4 -- no reload) + 7.2 (supervision-gain-vs-fraction forest plot, same
   slope/endpoint tests as the original, reusing _v2_sw_color/_v2_sw_marker
   from cell 45) + 7.3 (f x sw Macro-F1 heatmap, 3 side-by-side panels) +
   Section 8 header + load/feature-noise-figure/image-noise-figure (reads
   outputs/noise_robustness_nested_pbn/{feature,image}_noise.csv once (e)
   actually runs; prints "no data found" gracefully until then, same
   pattern the original Section 8 used). 65 -> 75 cells. Applied via the
   SAME readlines()-index-replace-writelines() technique as stage 19/20
   (notebook is 16MB+, over Read/NotebookEdit's limit) -- every new cell's
   source ast.parse()d before splicing, full JSON re-validated after.
   NOT executed (nbconvert), per instruction -- Section 8's cells will
   print "no data found" until (e) is actually submitted and merged.

22. nDCG@10 Section 2.6 mismatch (notebook vs. diagnose_train_test_overfit.py)
    diagnosed and fixed (2026-12-14)
-------------------------------------------------------------------------------
classification_nested.ipynb's Section 2.6 compact figure (cell "pribcdy7yd")
reported test=0.239 / training=0.260 (data_seed 2, 5 folds, f=1,
byol_preciseBN, sw=0, mean over folds) while
scripts/diagnose_train_test_overfit.py's overfit_diag_summary.csv reported
test=0.229 / training (train_final pool)=0.247 for the identical cell.
Backbone resolution, embedding source/normalisation, class set (20
columns), and the nDCG/IDCG formula itself were all confirmed IDENTICAL
between the two (resolve_run_dir vs. selected_run_dir resolve to the same
5 paths; both already used the same nDCG_all_classes formula, just two
independently-maintained copies of it). Two real causes found and fixed:

a. A stray `+ 1e-2` added to EVERY per-class nDCG value (test AND train)
   right before the Section 2.6 legend/macro numbers were computed (raw
   JSON lines ~5413/5427 of the old cell). `git blame` showed it started
   life as `+ 1e-6` -- a divide-by-zero guard for the old test/train ratio
   panel -- and was inadvertently bumped to `1e-2` in commit 1ea210e5
   ("Simplified figures", 2026-12-11), silently inflating both reported
   values by ~0.01. Removed entirely; no replacement guard is needed since
   the ratio panel it protected is gone (see (c) below).
b. The notebook's "training" row used the FULL labelled_train_projections.npy
   pool (train_final ∪ earlystop_final, 6077 rows/fold) while the
   diagnostic used train_final alone (5469 rows/fold) -- a genuine pool-size
   difference, not a bug per se, but inconsistent with what the diagnostic
   measures. Dropped; training is now train_final only, size-matched to the
   test pool (20 draws, same procedure/seed convention as the diagnostic's
   pool_size_control "test 1").
   scripts/compare_ndcg_notebook_vs_diag.py (kept, docstring now points
   here) reproduced the old cell's 0.239/0.260 to within 0.001 by applying
   both switches to the diagnostic's baseline, confirming these were the
   only two causes.

c. Fix applied to the Section 2.6 compact-figure cell (still id
   "pribcdy7yd", execution_count reset to null/outputs cleared since the
   content changed): now imports `ndcg_all_classes`/`macro_ndcg` from
   src/suplat/eval/retrieval.py and `load_fold_sw_splits`/`_subsample`
   from scripts/diagnose_train_test_overfit.py directly -- no notebook-
   local reimplementation of either the nDCG formula or the pool-loading
   logic, so this cell and that script can't silently diverge again. Rows
   are now: test (unchanged pool), train (train_final only, size-matched
   to test via 20 draws), and a new earlystop_final row (the labelled-but-
   never-supervised pool, within-pool nDCG, not size-matched -- same
   convention as the diagnostic's memorisation-check "test 3"). The old
   test/train ratio panel was replaced with two difference panels
   (test − train(matched), earlystop − train(matched)); all 20 classes are
   kept, but ones with <20 mean test members are hatched/greyed and every
   tick label now carries its mean test-pool member count. A new markdown
   cell ("ndcg_pools_intro") immediately above states which pool each row
   uses and documents the removed offset. Applied via the same
   readlines()-index-replace-writelines() raw-line-range technique as
   stage 19/20/21 (notebook is 16MB+); the new cell's source was
   ast.parse()d before splicing and the full notebook JSON was re-validated
   after. The notebook was then executed in full via `nbconvert --execute
   --inplace` (not left unexecuted this time, since the whole point was to
   confirm the new numbers) -- 0 error outputs across all 77 cells.

   New sw=0 macro check (hard assert in the cell, passes): test=0.2292 vs.
   diagnostic 0.2292 (diff +0.0000); train(matched)=0.2262 vs. diagnostic
   0.2269 (diff -0.0008) -- both within the 0.001 tolerance (the small
   train diff is expected: the cell's size-matching draws use a fresh
   per-fold `np.random.default_rng(0)`, not a bit-identical replay of the
   diagnostic's own single rng advancing across all its folds/sw/tests).

   New macro nDCG@10 per sw (mean over 5 folds, f=1):
     sw      test    train(matched)   earlystop
     0.0     0.2292  0.2262           0.2209
     0.05    0.2313  0.2363           0.2234
     0.1     0.2334  0.2473           0.2253
     0.5     0.2148  0.2233           0.2076
     1.0     0.2193  0.2326           0.2161
     10.0    0.2402  0.5468           0.2505
   (saved to outputs/notebook_nested_pbn/ndcg_compact_macro_by_sw.csv).
   Note sw=10's train(matched)=0.5468 vs. test=0.2402 and
   earlystop=0.2505 -- the same train/test overfitting signature
   diagnose_train_test_overfit.py's own docstring describes (train ~0.535
   vs. test ~0.240), now visible directly in the notebook figure, with
   earlystop (never supervised) confirming it's memorisation-specific
   rather than a general pool-size effect.

d. tests/test_ndcg_notebook_vs_diagnostic.py (NEW): confirms
   ndcg_all_classes called directly (the notebook's usage pattern) matches
   diagnose_train_test_overfit.py's pool_size_control()'s test_within
   field (the diagnostic's actual usage pattern) on a small synthetic
   embedding set; plus a guard that a perfectly-separated synthetic set
   gives nDCG@10 == 1.0 EXACTLY (no tolerance) -- a direct regression test
   for the "+1e-2" class of bug.

23. Paired significance test of the memorisation gap (issue 4) + notebook/
    diagnostic seed-mismatch root cause (2026-12-14)
-------------------------------------------------------------------------------
a. scripts/nb_test_memorisation_gap.py (NEW): Nadeau-Bengio corrected
   resampled paired t-test on d_k = train_final(size-matched-to-earlystop)
   - earlystop_final nDCG@10, per sw, over the 5 outer folds -- reads
   outputs/dataset_analysis/train_test_overfit/overfit_diag_per_fold.csv's
   t3_train_matched_mean / t3_earlystop_within columns (test 3's pair, NOT
   the t1_* columns, which are size-matched to TEST instead of earlystop).
   SEARCHED src/suplat/eval/ first per instruction: found
   paired_stats.py's `corrected_resampled_ttest` already implementing the
   exact requested formula (t = mean(d)/sqrt((1/K + n_test/n_train) *
   var(d, ddof=1)), df=K-1) -- reused directly, not re-derived. Only the
   one-sided p (H1: d>0, via scipy.stats.t.sf(t_stat, df) -- the classical
   one-sided p-value, NOT the same quantity as paired_comparison()'s
   existing `p_pos`, which is a different, Bayesian-flavoured P(Delta>0)
   reading and would have been the wrong thing to reuse here) and the 95%
   CI (t_crit * se, same se) were added on top, in the script.
   n_train/n_test: the OUTER cross-validation fold sizes (train_idx.npy/
   test_idx.npy under outputs/data_splits/2/cross_val_<k>/, NOT
   overfit_diag_per_fold.csv's own n_train_final/n_test columns, which
   describe the inner size-matching pools), averaged over the 5 folds
   since 7596 total sources doesn't divide evenly by 5: n_train=6076.8,
   n_test=1519.2 (used for every sw, since the outer split doesn't depend
   on sw). Output: outputs/dataset_analysis/train_test_overfit/
   overfit_nb_test.csv.

   Result: only sw=10 shows a significant memorisation gap --
     sw      mean_d    se_corr    t         p_one_sided   p_two_sided   95% CI
     0.0    -0.00591   0.01811   -0.326     0.620          0.761        [-0.056, 0.044]
     0.05    0.00349   0.02109    0.165     0.438          0.877        [-0.055, 0.062]
     0.1     0.00900   0.01532    0.588     0.294          0.588        [-0.034, 0.052]
     0.5     0.00306   0.01427    0.214     0.420          0.841        [-0.037, 0.043]
     1.0     0.00369   0.01386    0.266     0.402          0.803        [-0.035, 0.042]
     10.0    0.28321   0.01722   16.444     0.00004        0.00008      [0.235, 0.331]
   Consistent with stage 22's macro table (train(matched)=0.547 vs.
   earlystop=0.251 at sw=10, everything else close) -- now with a formal
   significance test behind it rather than just eyeballing the gap.

b. tests/test_paired_stats.py (+3 tests, all passing, 19/19 total in that
   file): correction term recovered from the function's own se**2/var_d
   output equals 1/K + n_test/n_train; a hand-worked example (diffs=
   [1,2,3,4,5], n_train=10, n_test=5 -> mean=3, var=2.5, correction=0.7,
   se=sqrt(1.75), t=3/sqrt(1.75), df=4) checked against that closed-form
   arithmetic plus an independent scipy.stats.t call for p (no simpler
   closed form exists for a Student-t tail); and n_test/n_train=0
   collapsing the correction to 1/K, reproducing scipy.stats.ttest_rel
   bit-for-bit.

c. Root cause of the notebook's sw=0 size-matched-train value (0.2262,
   stage 22) vs. the diagnostic's (0.2269): NOT a one-line seed mismatch --
   reported and left unfixed, per instruction. Pulled both scripts' actual
   per-fold numbers (overfit_diag_per_fold.csv's t1_train_matched_mean vs.
   the notebook's own ndcg_compact_perfold_f1.csv "train_matched_fold"
   rows) and found: fold 0 matches EXACTLY (0.227795 == 0.227795); folds
   1-4 all differ slightly (e.g. fold 1: 0.220709 vs. 0.220221). Cause:
   the notebook's cell creates a FRESH `np.random.default_rng(0)` for
   every single (fold, sw) pair (30 independent fresh-seeded RNGs), while
   diagnose_train_test_overfit.py's main() creates ONE rng ONCE and
   advances it SEQUENTIALLY across its entire nested loop (fold-major,
   then sw, then that cell's own 4 tests -- test1's 20 draws, test2's 0,
   test3's 20, test4's 60). Only the very FIRST (fold=0, sw=0.0) call in
   that sequence sees a truly fresh rng(0) state, which is exactly why
   fold 0 alone matches exactly and every other fold doesn't -- by fold 1
   the diagnostic's rng has already consumed ~600 draws from fold 0's full
   6-sw sweep. Making these bit-identical would require either the
   notebook replicating the diagnostic's entire draw-consumption order
   (fragile, deep coupling to an unrelated script's internal call
   sequence) or re-seeding the diagnostic's own rng per (fold, sw) --
   which would change overfit_diag_summary.csv's already-published numbers
   project-wide, a bigger decision than a one-line fix. The ~1e-3-level
   discrepancy this causes is already inside the 0.001 tolerance stage 22
   checked against, so nothing downstream is wrong, just not bit-exact.

d. The 2 pre-existing failing tests (named explicitly, as asked; NOT
   touched -- unrelated to this task, present before this session per the
   initial `git status` showing scripts/summarise_production_seed2.py
   already modified):
     tests/test_plot_forest_seed2_nested.py::
       test_nested_comparison_strings_match_write_paired_csv_nested_format
       -- checks that `nested_comparison_strings("linear", "encoder", 0.1,
       1.0)` returns comparison labels containing "Linear probe" (e.g.
       "Linear probe (encoder, f=1): sw=0.1 vs sw=0"); fails because the
       function currently returns "Linear" (no "probe").
     tests/test_summarise_production_seed2_nested.py::
       test_input_comparison_csv_nested_per_input_and_paired_rows --
       checks that `write_input_comparison_csv_nested`'s paired output row
       has comparison label "Linear probe (sw=0, f=1): projection vs
       encoder"; fails for the same "Linear" vs. "Linear probe" naming gap.
   Both point at the same underlying display-name change, in-progress
   before this session, not finished.

24. Order-independent subsampling seeds (make_rng) + per-point test-4
    distances saved (2026-12-14) -- v2 rerun prepared, NOT yet submitted
-------------------------------------------------------------------------------
a. src/suplat/eval/retrieval.py: new `make_rng(data_seed, fold, sw_index,
   test_id)` -- one independent rng per (fold, sw, test) cell, seeded via
   `np.random.SeedSequence([data_seed, fold, sw_index, test_id])`. Fixes
   stage 23's root cause directly (a single rng created once and advanced
   sequentially across the whole fold x sw x test loop, so only the very
   first cell processed got a "fresh" state). `kth_same_class_distance`
   was refactored (behaviour-preserving) to share its O(N^2) similarity-
   matrix setup with a new `kth_same_class_distance_per_point`, which
   returns every individual point's own k-th-neighbour distance (needed
   for (c) below) rather than one mean-per-class scalar.

b. scripts/diagnose_train_test_overfit.py: `run_one()` now builds
   `rng1`/`rng3`/`rng4` via `make_rng(data_seed, fold, _sw_index(sw),
   test_id)` for tests 1/3/4 (test 2, cross_retrieval, draws nothing).
   `_sw_index()` (new) looks up sw's position in the module's own
   canonical SW_VALUES list (NOT whatever --folds/--sw-values subset a
   given run passes) so a given sw always gets the same seed regardless
   of context. `--seed` is now a documented no-op (kept only so existing
   callers don't break). Verified empirically: ran the script twice with
   different --folds/--sw-values order/subsets (0 1 2 / 0.0 0.05 0.1 vs.
   2 1 0 / 0.1 0.0 0.05) -- the shared (fold, sw) cells' output rows were
   bit-for-bit identical (`DataFrame.equals` True), proving the fix
   actually works, not just that the code compiles.

c. Test 4 (local_distances) now also returns per_point_records (one
   representative draw -- draw index 0, from the SAME rng sequence as the
   aggregate stat, not an extra unseeded draw -- per split, size-matched
   to 608) when called with `collect_per_point=True` (main() always passes
   this now; existing callers get `[]` by default, so the return type
   changed from `dict` to `(dict, list)` -- the one existing test
   (test_local_distances_tighter_split_has_smaller_distance) was updated
   to unpack the tuple). Saved to NEW
   outputs/dataset_analysis/train_test_overfit/overfit_knn10_dist_per_point.parquet
   (columns: fold, sw, split, class, distance -- "class" is the integer
   label-column index 0-19, same order as labels_filtered.npy /
   ALL_CLASS_NAMES elsewhere in the repo, NOT a name string; falls back to
   .csv if pyarrow/fastparquet aren't available, though pyarrow 24.0.0 is
   installed in .venv so parquet was used). Verified on a 2-fold/2-sw
   smoke run: 15187 rows written, counts per (fold, sw, split) in the
   expected ~1200-1300 range (608 points x up to ~2 labels/point on
   average, since labels are multi-hot).

d. Old (v1, sequential-rng) outputs moved, not overwritten:
   outputs/dataset_analysis/train_test_overfit/{overfit_diag_per_fold.csv,
   overfit_diag_summary.csv, overfit_diag.png, overfit_nb_test.csv} ->
   .../v1_sequential_rng/ (compare_ndcg_notebook_vs_diag.csv left in place
   -- it's stage 22's own historical record, not something the diagnostic
   rerun will touch).

e. jobs/sbatch_diagnose_train_test_overfit.sh updated: --output/--error ->
   outputs/logs/nested_v1/overfit_diag_v2/ (dir created directly, per
   CLAUDE.md's logging rule), header comment rewritten for the v2
   rationale. Verified with `DRY_RUN=1 bash jobs/sbatch_diagnose_train_test_overfit.sh`
   locally (not via sbatch) -- prints the resolved (fold, sw) backbone
   dirs and "would run... Nothing written", confirmed nothing was written
   to outputs/. NOT SUBMITTED -- user submits.

f. notebooks/classification_nested.ipynb, Section 2.6 cell (id
   "pribcdy7yd"): `_tm_rng = np.random.default_rng(_SIZE_MATCH_SEED)`
   replaced with `_tm_rng = make_rng(_ds_n, _fold_id, _sw_index(_sw_val),
   test_id=1)`, importing `make_rng` from retrieval.py and `_sw_index`
   from diagnose_train_test_overfit.py (both already-imported modules,
   just new names pulled in) -- same helper, same canonical sw_index, as
   (b)'s diagnostic-script usage. `_SIZE_MATCH_SEED` dropped (no longer
   meaningful). `_train_final_size_matched_ndcg`'s docstring updated to
   match. Applied via the same readlines()-index-replace-writelines()
   technique as stage 19-22 -- NOTE: the plain `Edit` tool now REFUSES
   .ipynb files ("Use the NotebookEdit tool"), and NotebookEdit itself
   requires a prior in-conversation `Read`, which still fails on this
   16MB+ file -- the raw-line-splice Python-script approach is now the
   ONLY way to edit this notebook, not merely the preferred one. Every
   boundary was asserted against its exact expected text before writing
   (so a stale line-number assumption fails loudly instead of corrupting
   the file), JSON re-validated via both `json.load` and
   `nbformat.validate` after, and the touched cell's source `ast.parse`d.
   execution_count reset to null and outputs cleared (content changed).
   NOT executed via nbconvert this time -- deliberately deferred to stage
   24's own step 5 (run AFTER the v2 diagnostic job finishes), since the
   cell's own internal cross-check block compares its sw=0 numbers against
   outputs/dataset_analysis/train_test_overfit/overfit_diag_summary.csv,
   which won't exist at the new (v2, make_rng) seeding until that job
   produces it -- running the cell now, against the OLD stale v1 CSV
   (itself now moved to v1_sequential_rng/, so it would 404) or against no
   file at all, would be comparing against the wrong thing or nothing.

g. tests: src/suplat/eval/retrieval.py's and scripts/
   diagnose_train_test_overfit.py's shared test file,
   tests/test_diagnose_train_test_overfit.py, gained 4 (later +3 more,
   see (i)): make_rng gives identical draws for the same (data_seed,
   fold, sw_index, test_id) key regardless of what other keys were
   constructed first (burns through 5 unrelated keys' rngs before
   building the target key, then rebuilds it fresh, and checks the draws
   match -- directly exercises the "order independence" property, not
   just "doesn't crash"); make_rng gives different draws when any one of
   the four integers changes; kth_same_class_distance_per_point's values
   average back up to kth_same_class_distance's own per-class means
   exactly (shared matrix setup, different reduction); and
   local_distances' collect_per_point output shape/membership.

h. SECOND bug found and fixed, before submitting: the user asked to
   sanity-check (c)'s smoke-test row count (15187 for 2 folds x 2 sw x 3
   splits) against the naive expectation of 2x2x3x608=7296. Reconstructing
   the exact draw deterministically (now possible precisely BECAUSE of
   (a)/(b)) showed the subsample itself was always exactly 608 points
   (confirmed by re-deriving the expected per-point row count directly
   from each class's member count within that exact 608-point sample --
   matched the actual saved count exactly for every class) -- the >608
   row counts are correctly explained by multi-label sources contributing
   one row PER active class membership (not a bug), confirmed by checking
   that ~587-588 of every 608 sampled points appear in >=1 output row (a
   handful are dropped entirely when none of their classes have enough
   same-class neighbours in that specific sample).

   BUT while instrumenting this check with --n-draws 5 vs --n-draws 20,
   the "test" split's per-point output changed (1241 vs 1249 rows for one
   (fold, sw) cell) -- a real bug, not the multi-label effect: (c)'s
   design had the "representative" per-point draw reuse `rng4`'s own
   running state from the aggregate n_draws loop, which is just the FIRST
   subsample in that split's n_draws loop -- but earlystop_final is
   always already AT the 608 target size, so `_subsample()` returns it
   UNCHANGED, consuming ZERO draws from rng4 (not 1, not n_draws -- zero).
   Since `splits` is iterated train_final -> earlystop_final -> test, and
   earlystop_final silently consumes nothing, test's "first" real draw is
   actually rng4's (n_draws(train_final)+1)-th consumption -- which
   depends on --n-draws. Exactly the same CLASS of bug (a)/(b) fixed, one
   level down (within a single test-4 cell, across its 3 splits, instead
   of across fold x sw cells).

   Fix: local_distances() gained a `per_point_rng_factory` parameter --
   called ONCE PER SPLIT to get a brand-new, independent rng (run_one()
   passes `lambda: make_rng(data_seed, fold, sw_idx, test_id=4)`,
   deliberately NOT `rng4` itself), so the representative draw for a
   given split depends only on that split's own key and never on
   --n-draws or on any other split's consumption. Verified: re-ran the
   2-fold/2-sw smoke test at --n-draws=5 and --n-draws=20 -- per-point
   parquet outputs now `DataFrame.equals() == True` across the two (row
   count also shifted from 15187 to 15091 vs. the pre-fix smoke test,
   since the actual sampled draws changed -- expected, that number was
   never meaningful on its own, only the independence property is).

i. Added class_name column (user request) next to the integer `class`
   index, via `suplat.data.label_sets.ALL_CLASS_NAMES` (the same 20-name,
   0-19-ordered list used as the canonical label order project-wide) --
   kept `class` too since it's the stable join key back to
   labels_filtered.npy's columns, class_name is for readability only.

   3 more tests added for (h)'s fix: collect_per_point=True with no
   per_point_rng_factory (the old call signature) returns `[]`, not an
   error; collect_per_point with a factory returns up to matched_size
   rows per split, as before; and the regression guard itself -- same
   synthetic splits (earlystop_final sized to exactly match target_size,
   reproducing the bug's precondition), run twice with --n-draws 3 vs 25,
   asserting the sorted per_point output is IDENTICAL (this test fails
   against the pre-fix code, confirming it actually catches the bug, not
   just documents the intent). Full suite: 391 passed, 40 skipped, same 2
   pre-existing unrelated failures as before (named in stage 23(d), still
   untouched).

Stage 24's "next steps" above are DONE (2026-12-14, after the v2 job
finished at 10:45): nb_test_memorisation_gap.py rerun on the v2 per-fold
CSV (sw=10 still the only significant memorisation gap, t=12.79,
p_one_sided=0.00011 -- slightly different t/se than the v1-seeding run
since the actual draws changed, same conclusion); notebooks/
classification_nested.ipynb's Section 2.6 cell rerun -- sw=0 macro check
now shows diff=+0.0000 for BOTH test and train(matched) (EXACT, not just
within 1e-3, confirming stage 24's fix). Old (v1 sequential-rng, from
stage 22's own report) vs. new (v2, make_rng) macro values per sw:
  sw      test (old->new)      train_matched (old->new)   earlystop (old->new)   max|diff|
  0.0     0.2292 -> 0.2292      0.2262 -> 0.2275            0.2209 -> 0.2209        0.0013
  0.05    0.2313 -> 0.2313      0.2363 -> 0.2349            0.2234 -> 0.2234        0.0014
  0.1     0.2334 -> 0.2334      0.2473 -> 0.2489            0.2253 -> 0.2253        0.0016
  0.5     0.2148 -> 0.2148      0.2233 -> 0.2233            0.2076 -> 0.2076        0.0000
  1.0     0.2193 -> 0.2193      0.2326 -> 0.2323            0.2161 -> 0.2161        0.0003
  10.0    0.2402 -> 0.2402      0.5468 -> 0.5466            0.2505 -> 0.2505        0.0002
test/earlystop are EXACTLY unchanged (no randomness involved in either);
only train_matched shifts (new seeding scheme), max 0.0016 at sw=0.1 --
nothing >= the 0.002 flag threshold.

Also fixed per user request while here: scripts/diagnose_train_test_overfit.py's
make_figure() (overfit_diag.png, the 4-panel per-sw diagnostic figure) used
a LINEAR sw x-axis, squashing the five sw<=1 points into the left tenth of
each panel since sw=10 dominates the scale -- changed to equally-spaced
categorical x positions (np.arange(len(sw_sorted))) with sw-value tick
labels, and overfit_diag.png regenerated directly from the already-saved
overfit_diag_per_fold.csv (no job rerun needed, make_figure() is a pure
function of that CSV).

25. train_final/earlystop_final/test KNN-10 class-aware heatmap + histogram
    (replaces rows 2/3 of the old Train-vs-Test Euclidean figure) (2026-12-14)
-------------------------------------------------------------------------------
Located the figure to change: notebooks/classification_nested.ipynb, cell
id "traintest_merged_umap" (execution_count 15 at the time) -- a 3-row x
N-col figure (Row 1 UMAP train vs test, Row 2 2x2 mean Euclidean distance
matrix [Train, Test], Row 3 within/cross-split KDE), saved as
outputs/notebook_nested_pbn/dist_traintest_{_ls_str}.pdf. Per instruction,
that cell is UNTOUCHED; a NEW markdown cell ("knn10_intro") + NEW code
cell ("traintest_knn10") were inserted immediately after it, saving to a
NEW filename (..._knn10.pdf) instead.

a. src/suplat/eval/retrieval.py gained two ADDITIVE functions (neither
   existing kth_same_class_distance/kth_same_class_distance_per_point nor
   _kth_same_class_distance_matrix were touched, to avoid any risk to the
   already-running stage-24 v2 job or its already-validated numbers):
     - kth_same_class_distance_at_k(sim, query_labels, pool_labels, k,
       self_adjust) -- generalises kth_same_class_distance to cross-pool
       retrieval (query pool != candidate pool) the way ndcg_at_k
       generalises ndcg_all_classes, including the same self_adjust
       contract. VERIFIED (by test, not just inspection) that calling it
       same-pool with self_adjust=True reproduces kth_same_class_distance
       EXACTLY, on both synthetic data and real fold=1/sw=10
       earlystop_final data (max abs diff 0.0).
     - kth_same_class_distance_per_point_mean(proj_norm, labels, k) --
       one value per POINT (mean over its own active classes, so a
       multi-label point counts once, not once per label, unlike
       kth_same_class_distance_per_point), returns (point_distances,
       n_dropped) where n_dropped counts points with no class reaching k
       members in the sample.
   4 new tests in tests/test_diagnose_train_test_overfit.py (that file's
   own docstring already claims retrieval.py coverage): the at_k/
   same-pool equivalence; at_k cross-pool genuinely differs from within-
   pool (tight-vs-diffuse sanity check); per_point_mean correctly
   averages a hand-built multi-label point's two per-class distances; and
   per_point_mean drops (not NaN-includes) points with no qualifying
   class, counting them in n_dropped.

b. New cell design:
     - Row 1 (UMAP): byte-for-byte the SAME plotting code as the cell
       above (island detection, inset corners, _pad_t_tt padding), reading
       the SAME _tt_umap_data/_sw_vals_tt the old cell already computed --
       not recomputed, not re-fit.
     - Row 2 (3x3 heatmap, train_final/earlystop_final/test x same):
       DIAGONAL cells call diagnose_train_test_overfit.py's
       local_distances() DIRECTLY (same make_rng(data_seed, fold,
       sw_index, test_id=4) seeding as that script's own test 4), so they
       reproduce overfit_diag_summary.csv's t4_{split}_mean columns
       exactly, not approximately -- this IS the diagonal check's whole
       point. OFF-diagonal cells use the new kth_same_class_distance_at_k
       with self_adjust=False, both query and pool split size-matched to
       608 and averaged over 20 draws, same aggregation order (per class
       then over classes) as the diagonal. Off-diagonal cells get their
       OWN test_id per (query, pool) pair (10-18, clear of the
       diagnostic's own 1-4) via the SAME make_rng() helper -- a
       figure-local test_id convention, not a new seeding mechanism.
       One shared Purples colour scale + single colourbar across all 4 sw
       panels, 3-decimal cell annotations.
     - Row 3 (histogram): kth_same_class_distance_per_point_mean, one
       representative draw per fold per split via a FRESH make_rng(...,
       test_id=4) call per split (same convention as stage 24's
       per_point_rng_factory fix -- NOT entangled with the aggregate
       draws above), all 5 folds pooled per sw. Legend: mean per split;
       overlap coefficient (trapezoid of min(KDE_train, KDE_earlystop))
       between train_final and earlystop_final specifically. Same x-axis
       (shared across all 4 sw panels) labelled "cosine distance to 10th
       same-class neighbour". n_dropped per split (summed over the 5
       folds' representative draws, out of 5*608=3040 points considered)
       reported in a figure-footer caption, per instruction.
   sw panels: reused the cell above's own _sw_vals_tt directly (already
   exactly [0, 0.1, 1.0, 10.0] after that cell's {0.05, 0.5} exclusion),
   guaranteeing Row 1 can never drift from the cell it's reusing data from.

c. Process note: a smoke-test harness (1 fold, 5 draws, 2 sw, against the
   REAL outputs/ tree for realistic numbers) accidentally executed the
   cell's diagonal-check block, which reads
   outputs/dataset_analysis/train_test_overfit/overfit_diag_summary.csv --
   violating the explicit instruction not to touch that directory while
   the stage-24 job was running. Caught and reported immediately, before
   taking any further action; the user confirmed the job had in fact
   already finished at 10:45 and the read caused no harm. Lesson for next
   time: when a smoke test's SOURCE CODE itself conditionally reads a
   path outside the test's intended scope (here: an `if path.exists():
   read` guard that's meant to gate a LATER, deliberate step, not the
   smoke test), point the harness's root/outputs path at something that
   provably does NOT contain that file, rather than trusting the
   conditional not to fire.

d. Full run (all 5 folds x 4 sw x 20 draws, via nbconvert on the whole
   notebook, after the user confirmed the v2 job was done): 0 error
   outputs across all 79 cells. Diagonal check -- EVERY one of the 12
   cells (4 sw x 3 splits) matched overfit_diag_summary.csv to diff
   +0.0000/-0.0000 (exact, not just within the 0.002 tolerance asked
   for, since the diagonal literally calls the same function with the
   same seed):
     sw=0:   train=0.7450  earlystop=0.7526  test=0.7450
     sw=0.1: train=0.7228  earlystop=0.7405  test=0.7331
     sw=1:   train=0.6548  earlystop=0.6749  test=0.6648
     sw=10:  train=0.3659  earlystop=0.5617  test=0.5590  (matches the
       user-supplied v2 reference values exactly: 0.366/0.562/0.559)
   n_dropped per split (out of 3040 points/split): sw=0 {train=111,
   earlystop=96, test=95}; sw=0.1 {86, 96, 81}; sw=1 {74, 96, 100};
   sw=10 {108, 96, 100} -- earlystop_final's count is identical across
   every sw (96) since its fixed 608-point pool and label composition
   never change with sw, only the backbone embedding does, and class-size
   eligibility depends only on labels.
   Outputs: outputs/notebook_nested_pbn/dist_traintest_initial_knn10.pdf
   (NEW, old dist_traintest_initial.pdf untouched/still present). Full
   test suite: 395 passed, 40 skipped, same 2 pre-existing unrelated
   failures as before (stage 23(d), still untouched).

e. 5 visual fixes to the same cell, all data/numbers UNCHANGED (see
   verification below) (2026-12-14):
     1. Colourbar overlapped the sw=10 panel -- it was added via
        `fig.colorbar(im, ax=axes_row)`, which shrinks every row-2 axis to
        make room and, combined with tight_layout()/subplots_adjust()
        running afterwards, ended up overlapping the last panel instead
        of sitting beside it. Fixed: added as its OWN axis
        (fig.add_axes([...])), positioned relative to the row's LAST
        panel's position, AFTER the main layout is finalised.
     2. Heatmap column labels were rotated 45 deg and cut off, with no
        row/column axis titles. Fixed: horizontal "Train"/"Earlystop"/
        "Test" labels (also shortened "Train (final)" -> "Train"
        everywhere, including the histogram legend, for consistency);
        "query" as a y-axis label (room exists to the left) and "pool" as
        an axis TITLE above the heatmap, NOT an x-axis label below it --
        an xlabel has nowhere to render with hspace=0 between rows 2/3
        and was being silently clipped/hidden behind row 3's legend; the
        row 1/row 2 gap had room instead.
     3. The histogram legend overlapped a separate `ax.text()` overlap
        annotation in the same corner. Fixed: the overlap value is now a
        LEGEND ENTRY (an invisible Line2D handle with the overlap text as
        its label) appended to the real legend, not a second competing
        text element; reworded to "overlap(train, earlystop) = X.XX";
        legend fontsize reduced to 5.5.
     4. Large empty space between the histograms and the x-axis label --
        caused by an oversized bottom margin (subplots_adjust(bottom=0.10))
        and a separate dropped-point-count caption at y=-0.04 PLUS the
        supxlabel at y=-0.08, both competing for an enlarged margin that
        no longer needs to exist once the caption is gone. Fixed: removed
        the on-figure caption entirely (dropped-point counts now go to
        this handover doc -- see (d) above -- and are still printed as
        plain text in the cell's own output, just not drawn on the
        figure); reverted bottom margin/supxlabel-y to the SAME values the
        untouched cell above (dist_traintest_initial.pdf) already uses
        (bottom=0.06, y=-0.02) -- that figure's spacing was already
        correct/established, no need to re-derive it.
     5. Row 2 (heatmap) is a class-macro mean (aggregate per class, then
        average over classes) while Row 3 (histogram) is a per-source
        mean (average over a point's own active classes) -- both correct,
        but visually inconsistent side by side with no indication of the
        difference (e.g. sw=0's heatmap diagonal ~0.745 vs. histogram
        means ~0.615-0.619). Fixed: tagged directly on each row's one
        shared axis label -- the colourbar label gained "(class-macro
        mean)", the shared x-axis label gained "(per source)".

   Verification that cell 1-5's fixes didn't change any NUMBER: the cell's
   DATA-COMPUTATION code (everything before the plotting section) was not
   touched at all, only matplotlib calls -- confirmed by re-running and
   diffing the printed heatmap arrays / n_dropped counts / diagonal-check
   table against the prior run's output: BIT-IDENTICAL in every cell.

   Rerun mechanics -- genuinely "only the figure cell", not a disguised
   full rerun: this cell depends on state built by ~20 earlier cells
   (CONFIG, OUTPUTS_ROOT, _tt_umap_data, _sw_vals_tt, ...), so some
   dependency-cell re-EXECUTION is unavoidable to get correct in-kernel
   state -- but their STORED outputs in the saved .ipynb were never
   touched: used nbclient directly on a throwaway deep-copied prefix of
   the notebook (cells 0..target_idx, running in a disposable kernel),
   then copied back ONLY the target cell's resulting output into the
   REAL notebook object before saving -- verified by a full cell-by-cell
   equality diff against a pre-run backup: exactly ONE cell (id
   "traintest_knn10") differs, everything else byte-identical. A code
   cell was also inserted into the THROWAWAY copy only (never saved) right
   after OUT_DIR's definition, reassigning OUT_DIR to a temp directory, so
   every dependency cell's figure/CSV writes (umap_sweep_*.pdf,
   ndcg_compact.pdf, etc. -- all OUT_DIR-derived) landed there instead of
   the real outputs/notebook_nested_pbn/; the few UMAP .npy caches that
   live OUTSIDE OUT_DIR (under outputs/final_byol/.../byol_preciseBN/) are
   all guarded (load-if-exists-and-shape-matches, else fit+save) and every
   one hit cache (confirmed: no "fitting UMAP" message appeared in the
   scratch run's output), so nothing was written there either. Verified
   with sha256 checksums of all 46 files under outputs/notebook_nested_pbn/
   before vs. after: IDENTICAL. The fixed cell's own real output
   (dist_traintest_initial_knn10.pdf) was then copied from the scratch
   directory to its real path directly (file content is OUT_DIR-
   independent), and the one stored "Saved -> ..." output line that had
   captured the scratch path was corrected to the real path (text-only
   fix, not a re-execution).

   An initial attempt to do this via a straightforward "execute a
   truncated copy, write the whole prefix back" approach was correctly
   BLOCKED by the auto-mode safety classifier (it would have overwritten
   every prior cell's stored outputs too, not just the target cell) --
   the approach above was the fix, confirmed safe by the user before
   proceeding.

26. Class-coloured UMAP: train_final vs. earlystop_final, sw=0 vs. sw=10
    (NEW cell, Section 2.2, INSERTED NOT EXECUTED -- user runs it) (2026-12-14)
-------------------------------------------------------------------------------
Two new cells (markdown "umap_class_train_es_intro" + code
"umap_class_train_vs_earlystop") inserted into notebooks/
classification_nested.ipynb directly after the "traintest_knn10" cell
(verified: exactly these 2 cells added, all 79 prior cells byte-identical
and in original order). execution_count=null, outputs=[] -- NOT run, per
instruction (user runs it themselves after closing/reopening in VS Code).

a. Fold/cache (reused, no new UMAP fit): cross_val_1 (same single-
   representative-fold convention as the rest of Section 2.2), reusing
   `_tt_umap_data[sw]["umap"]` from the "Train-vs-Test UMAP" cell above.
   Verified the row-mapping (train_index.npy -> train_final_idx_f1.npy/
   earlystop_final_idx_f1.npy, same logic as
   diagnose_train_test_overfit.py's load_fold_sw_splits) gives disjoint,
   in-range rows for both splits, on the real cache files:
     sw=0:  .../pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/.../cross_val_1/
            data/byol_preciseBN/umap_traintest_projections_l2norm.npy
     sw=10: .../pd128_qext_v1_wd1e-3_lrconst_sw10_f1_labelfix/.../cross_val_1/
            data/byol_preciseBN/umap_traintest_projections_l2norm.npy

b. Group definition -- asked the user to resolve an ambiguity before
   writing any code: the "Base label groups" markdown table (Section 0)
   lists classical/initial/morphology/environment/full, but classical
   (FRI, FRII) is a strict SUBSET of initial, and full is the universal
   set -- neither is usable for a single-group colouring rule (using
   "full" would make every point trivially multi-group). User confirmed:
   use the 3 that partition all 20 classes disjointly -- initial (cols
   0-4), morphology (5-15), environment (16-19) -- matching the SAME
   partition already used elsewhere in the notebook (the Section 7.3-era
   k-curve group panels).

c. Multi-group fraction (computed on earlystop_final's fixed 608 points,
   sw-independent): 59.0% belong to >1 group -- far above the 20%
   threshold, so used the "colour by rarest active group" rule (not a
   single dark-grey "multiple" colour, which would hide most points).
   Rarity order (by overall frequency across the full 7596-source
   dataset): environment 2.9% < morphology 58.1% < initial 96.8%.
   4 colour categories total: initial, morphology, environment, "none"
   (points matching 0 of the 3 groups).

d. Size-matching: train_final subsampled to 608 via
   make_rng(data_seed, fold=1, sw_index, test_id=5) -- test_id=5 is NEW
   (diagnose_train_test_overfit.py's own tests use 1/3/4), so this
   figure's draw can never silently collide with/reuse another test's
   random sequence. earlystop_final is already exactly 608 (no-op
   subsample call, consistent with the stage-24/25 convention).

e. sw=10 inset region selection -- "highest train_final density" was
   genuinely ambiguous (raw count vs. spatial density), resolved by
   checking which gives a sensible result against the figure's own
   stated purpose ("so the tight training knots are visible against
   earlystop"): the two LARGEST islands by raw train_final count (84 and
   94 points) turned out to have earlystop_final counts that were EQUAL
   OR HIGHER there too (ordinary shared class structure, not a
   memorisation signature) -- picking by raw count would have shown NO
   contrast at all. Switched to count-per-bounding-box-area ("density"
   in the literal/spatial sense), restricted to islands with >=20
   train_final points AND train_final actually denser than earlystop_final
   there: island 6 (train_final=32, earlystop_final=17 of 608 each,
   density ratio 1.88x) -- confirmed visually in the smoke-test render
   (see (f)): the inset clearly shows a tight train_final knot at sw=10
   against a much more diffuse earlystop_final in the identical box.

f. Smoke-tested in a scratch script (tests/claude/handover-nested-cv.md
   editing rules: ast.parse the cell source, validate notebook JSON after
   splicing, AND run the actual plotting code) against the REAL cached
   UMAP coordinates (no synthetic substitution needed here, unlike stage
   25's smoke test, since nothing needs fitting -- these are existing
   .npy files, cheap/fast to load directly) -- output written to
   /tmp/.../scratchpad/fig_out_umap_class/, NOT outputs/. Ran in ~17s
   end-to-end; island selection matched the independent manual analysis
   exactly (island 6, tf=32/es=17). Visual check: sw=0 panels show
   diffuse, near-identical class distributions for both splits (as
   expected, no supervision signal yet); sw=10 shows train_final forming
   visible tight sub-clusters (the "Initial"/blue class in particular)
   while earlystop_final stays spread out, most clearly in the inset.

g. Full test suite (unaffected -- no src/scripts/tests changes this
   stage): 395 passed, 40 skipped, same 2 pre-existing unrelated failures
   as before (stage 23(d), still untouched).

27. Class x class neighbour-composition/enrichment heatmap + per-source
    own-class fraction KDE (_knn10 companion to the "Initial
    classification" UMAP + 5x5 distance-matrix figure) (2026-12-14)
-------------------------------------------------------------------------------
Located the figure to change: notebooks/classification_nested.ipynb, cell
id "umkdemrg01" ("Initial classification: UMAP + 5x5 distance matrices +
intra/inter-class KDE"). Confirmed its current data scope first (asked for
by the user before any code): Row 1 (UMAP) reads `_sw_test_data` and Rows
2/3 (5x5 Euclidean distance matrix, intra/inter KDE) read `_sw_l2_data` --
BOTH are a single fixed fold (cross_val_1, the "single-backbone anchor"
fallback), never averaged over the 5 CV folds, unlike this new figure's
Row 2/3. Per instruction, that cell is UNTOUCHED; a NEW code cell
("class_knn10_enrichment") was inserted immediately after it (between
"umkdemrg01" and "f0cuzdiyy3p"), saving to a NEW filename
(..._knn10.pdf) instead of overwriting umap_dist_class_{_ls_str}.pdf.

a. src/suplat/eval/retrieval.py gained two ADDITIVE functions (nothing
   existing touched):
     - neighbor_class_fractions(sim, pool_labels, k) -- per-query fraction
       of its k nearest pool neighbours carrying each pool class; the
       shared core both Row 2 and Row 3 read off (same relationship as
       ndcg_at_k -> ndcg_all_classes).
     - neighbor_composition_at_k(sim, query_labels, pool_labels, k,
       self_adjust) -- the class x class composition matrix (mean
       per-class neighbour fraction for queries of class i) plus
       pool_freq (class j's frequency within class-i queries' candidate
       pool, used to turn composition into a chance-enrichment ratio:
       composition/pool_freq, 1 = chance). self_adjust=True excludes a
       class-i query's own membership from its own candidate pool only
       (pool_freq[i,i] uses (count_i - 1)/(N-1); pool_freq[i, j!=i] stays
       unadjusted) -- same convention as kth_same_class_distance_at_k's
       self_adjust everywhere else in this module.
   5 new tests in tests/test_diagnose_train_test_overfit.py: tight
   clusters give >95% own-class neighbour fraction; one-hot labels'
   per-query fractions sum to exactly 1; a hand-built 2-class example
   verifies pool_freq's self-exclusion arithmetic exactly (not just
   approximately); random (chance) labels give enrichment ~= 1 everywhere
   (atol=0.25); tight clusters give diagonal enrichment > 2x, off-diagonal
   < 0.5x. Full suite: 400 passed (28 in this file, +5 from this stage),
   40 skipped, same 2 pre-existing unrelated failures as before (stage
   23(d), still untouched) -- no new breakage.

b. New cell design (3 rows x N cols, sw in {0, 0.1, 1, 10} via the cell
   above's own `_sw_vals_cl`, guaranteeing identical columns):
     - Row 1 (UMAP): byte-for-byte the SAME plotting code as the cell
       above's CURRENT (already bottom-strip-fixed, see the island-inset
       placement fix earlier this session) Row 1 -- same `_sw_test_data`/
       `_find_islands`/`_pad_t_um`, not recomputed, including the
       bottom-strip island-inset layout (not the old corner overlay).
     - Row 2 (5x5 enrichment heatmap): queries and pool are test sources
       only (self excluded via sim diagonal = -inf), restricted to PURE
       single-class sources -- the SAME `_pure_mask` definition the cell
       above's 5x5 Euclidean matrix uses (exactly one of the 5 initial-
       class flags active; impure/unlabelled sources excluded entirely,
       same as before). Per (sw, fold), `load_fold_sw_splits()` (already
       used by the stage-25 KNN-10 cell; re-imported here under a fresh
       `_cc_` alias, no reimplementation) loads L2-normalised
       byol_preciseBN test projections + labels; `neighbor_composition_at_k`
       (k=10, self_adjust=True) gives that fold's composition/pool_freq;
       log2(composition/pool_freq) is averaged over the 5 folds (plain
       nanmean -- unlike stage 25's cell, there is only ONE pool size here
       (the fold's full pure-class test set), so no subsampling/draws or
       make_rng() seeding is needed at all). One shared diverging
       (RdBu_r, centred at 0) colour scale across all 4 sw panels; cells
       annotated with the LINEAR enrichment value (2**log2, 2 decimals),
       not the log2 value itself.
     - Row 3 (KDE): neighbor_class_fractions's diagonal entry (fraction of
       a query's 10 nearest neighbours sharing ITS OWN class), one curve
       per class (class_colors, same order as `_INIT_NAMES_CL`), legend
       with per-class means, pooled over all 5 folds' test sources,
       shared x-axis [0, 1] across all 4 sw panels.
   Real numbers (all 5/5 folds found for every sw): own-class diagonal
   enrichment ranges ~1.3x (FRII, weakly separated from FRI) to ~16-21x
   (Spirals at sw=10); FRI/FRII are mildly enriched with EACH OTHER too
   (0.45-0.59x is still depletion, i.e. not confused) while Hybrids is
   depleted against literally every other class (makes sense: a
   "hybrid" of FRI/FRII sits between both, so its neighbours skew FRI/
   FRII more than hybrid-hybrid) -- own-class KDE means ranked
   FRII (0.81-0.85) > FRI (0.55-0.64) > Hybrids (0.50-0.62) > Rel.doubles
   (0.39-0.51) > Spirals (0.24-0.34), consistent across all 4 sw, with a
   small but consistent own-class increase from sw=0 to sw=10 for every
   class.

c. Smoke-tested in TWO stages, per instruction (notebook not executed;
   user has it open in VS Code and closes it before any edit lands):
     1. `exec()`-ing the LITERAL new-cell source string (read from the
        same scratch file later spliced into the notebook, not a
        separately-retyped copy) inside a harness namespace -- REAL
        `_find_islands`/retrieval.py/`load_fold_sw_splits` against REAL
        outputs/ fold data for the retrieval/enrichment math (so the
        printed log2 numbers above are real, not synthetic), with only
        Row 1's UMAP coordinates synthesised (fitting UMAP from scratch
        here would need the whole notebook's state) -- including one
        synthetic detached island, specifically to exercise the inset-
        placement branch. Ran end-to-end with no exceptions; rendered
        figure visually checked (saved to /tmp/.../scratchpad/, not
        outputs/): heatmap colours/annotations and KDE legend all
        correct, island inset sits below the main scatter as expected.
     2. JSON-validity + cell-order check after splicing the real cell
        into the notebook file directly (`json.load` succeeds; cell
        order is exactly ...umkdemrg01, class_knn10_enrichment,
        f0cuzdiyy3p...; `compile()` on the inserted cell's own source
        succeeds).
   execution_count=null, outputs=[] on the inserted cell -- NOT run, per
   instruction.

Next steps (not started)
-------------------------
- scripts/compare_pbn_selection.py's diff (stage 15: 41/50 selections
  changed, RF_projection notably unchanged 0/5) was about HYPERPARAMETER
  selection, not final F1 -- nothing in today's results check contradicts
  it, but it hasn't been cross-referenced against the final numbers above
  (e.g. whether the folds where selection changed are the same folds that
  underperform).
- Decide whether/how to use the per-group per-fold selections from stage 9
  downstream (e.g. a --split-mode final run of the winners, analogous to
  the BYOL final-backbone stage) — superseded in practice by stage 12's
  --layout nested production pipeline, which already does this.
- The wd=1e-1 dominance pattern across almost every group/fold selection
  (see stage 9) might be worth a dedicated sensitivity check before
  reporting it as "the" selected hyperparameter in any writeup.
- Section 7's variant B (backbone fixed at f=1, classifier-only fraction
  sweep -- the original's Linear-probe curve, read from the legacy
  finetuned_frac_cv5/) -- decided NOT to build this (see stage 21(b) for
  the original framing). At sw=0, variant A's backbone is already
  f-independent (sw=0 training never depends on f, stage 6/21(a)), so
  variant A's sw=0 points ARE "fixed backbone + classifier trained on
  fraction f" -- exactly what variant B would add. No remaining gap.
- jobs/sbatch_noise_robustness_nested_pbn.sh (+ _merge.sh) have NOT been
  submitted yet (DRY_RUN-verified only, stage 21) -- submit, then re-run
  classification_nested.ipynb's Section 8 cells to get real figures instead
  of "no data found".
- claude/handover-nested-cv.md (this file) did not exist on disk before
  2026-12-06 — it was reconstructed from conversation history at the user's
  request. If a differently-detailed version existed elsewhere, reconcile.
