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

Next steps (not started)
-------------------------
- Check jobs/submit_pbn_chain.sh's chain (5564402-5564410) actually
  completed cleanly (`sacct -j 5564402-5564410 --format=JobID,JobName,State,ExitCode`)
  before running the three manual follow-up commands stage 12 lists.
- Run the three manual follow-up commands (merge_rankme_csv.py,
  compare_pbn_selection.py, the final check_nested_production.py +
  summarise_production_seed2.py audit) once their respective jobs finish.
- Once production_nested_seed2_pbn/summary/ exists: actually execute
  notebooks/classification_nested.ipynb (nbconvert --execute --inplace,
  same convention as classification_v2.ipynb) and fix the two flagged
  gaps in Section 3/Section 4 if those figures/tables are actually
  needed, rather than leaving them pointed at the old v2 path.
- scripts/compare_pbn_selection.py's diff output decides whether the
  pbn-recalibrated tuning grid actually picked DIFFERENT hyperparameters
  than the pre-recalibration one — worth a quick look once available,
  independent of whether the final F1 numbers moved.
- Decide whether/how to use the per-group per-fold selections from stage 9
  downstream (e.g. a --split-mode final run of the winners, analogous to
  the BYOL final-backbone stage) — superseded in practice by stage 12's
  --layout nested production pipeline, which already does this.
- The wd=1e-1 dominance pattern across almost every group/fold selection
  (see stage 9) might be worth a dedicated sensitivity check before
  reporting it as "the" selected hyperparameter in any writeup.
- claude/handover-nested-cv.md (this file) did not exist on disk before
  2026-12-06 — it was reconstructed from conversation history at the user's
  request. If a differently-detailed version existed elsewhere, reconcile.
