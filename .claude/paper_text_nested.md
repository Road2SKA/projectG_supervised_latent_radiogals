Draft paper text: nested-CV pipeline, precise-BN recalibration
================================================================

Status: DRAFT, plain language, for editing into the paper proper. Written
2026-12-08 while the precise-BN production chain (jobs 5564402-5564410,
see claude/handover-nested-cv.md stage 12) is still running, so none of
the numbers below that depend on its output exist yet -- marked TODO
where that applies. Everything else is measured.

Nested cross-validation
------------------------
We evaluate with 5-fold outer cross-validation (data seed 2): the 7596
labelled sources are split into 5 roughly-equal folds (1519-1520 test
sources per fold, 6076-6077 remaining for training), and every result we
report is averaged over the 5 outer folds, each fold's test sources never
seen by anything trained or tuned on that fold.

Within each outer fold we use a single inner split, not a second
cross-validation loop. Concretely (fold 0's sizes shown; the other 4
folds are within 1 source of these):
  - Hyperparameter tuning: the training pool (6076 sources) is split into
    train_tuning (4374), earlystop_tuning (486), and a held-out val
    (1216) set. Models are trained on train_tuning, early-stopped on
    earlystop_tuning, and the hyperparameter choice is scored on val --
    a genuinely separate set from early-stopping.
  - Final (production) training, once hyperparameters are fixed: the
    SAME training pool is split differently, train_final (5469) and
    earlystop_final (608). The final model early-stops on earlystop_final
    and that is also the number we report pre-test (the tuning val set is
    not reused here).
TODO: confirm this matches the split terminology used elsewhere in the
paper (we may already have different names for "tuning" vs "final" split
roles in an earlier chapter -- reconcile before this goes in).

Label-Informed BYOL (LI-BYOL) and the early-stop contamination fix
--------------------------------------------------------------------
LI-BYOL (our name for BYOL pretraining with a supervised "friend loss"
term added, weight w_sup) lets a small label budget shape the pretrained
representation. The labels available to this loss are controlled
separately from which images are used for the (label-free) self-
supervised loss: the friend loss only ever sees a label if that image is
in the current labelled-fraction pool.

We found and fixed an early-stop contamination bug: by default, every
image in the labelled pool is friend-loss-eligible, including the
subset that a downstream classifier later uses as its early-stopping
set. The classifier early-stops using a model (the backbone) that had
already learned to separate exactly the images it is stopping on --
an information leak, not a genuine held-out signal. For sw>0 cells this
inflated the early-stop accuracy to roughly 0.96-1.0, close to ceiling;
the same cells read a value around 0.8 (matching the sw=0, no-friend-loss
baseline) once fixed.

The fix restricts which labelled images are friend-loss-eligible during
pretraining to the ones the downstream classifier will actually train on
(excluding its own early-stop set) -- every backbone used for the
reported production numbers is retrained this way.

Precise BatchNorm recalibration after training
------------------------------------------------
Separately, we found that LI-BYOL's shared BatchNorm statistics can drift
away from a value consistent with the final learned weights. Every
forward pass during pretraining -- including the friend loss's forward
pass over only the (small, label-restricted) labelled subset of a batch
-- updates the SAME BatchNorm running statistics as the much larger,
representative unlabelled forward pass, with the same fixed momentum,
regardless of how small w_sup is. The embeddings we extract for
downstream use are computed in eval mode, i.e. against these running
statistics directly; this drift is invisible to any diagnostic computed
in train mode (which always uses a batch's own live statistics), so it
went undetected until we checked the saved eval-mode embeddings
specifically.

We recalibrate BatchNorm statistics after training completes, following
Wu & Johnson (2021, "Rethinking 'Batch' in BatchNorm"): reset every
BatchNorm layer's running statistics, then run additional forward passes
(no backward pass, no change to any learned weight) over the model's own
pretraining images to re-estimate statistics consistent with the final
weights. No labels are used and nothing is retrained.

TODO (numbers pending the running chain): of the backbones trained with
w_sup>0, 14/65 showed clear signs of this collapse in their saved
embeddings before recalibration; none of the w_sup=0 backbones did (see
next section for why). On a 4-backbone spot check, recalibrating the
affected backbones produced a large downstream classification
improvement; the full-pipeline before/after numbers from the running
production chain are not yet available.

Why the exploratory BYOL hyperparameter sweep was not recalibrated
---------------------------------------------------------------------
Our hyperparameter sweep over BYOL pretraining settings is run entirely
at w_sup=0 (no friend loss at all). Because the drift mechanism above is
triggered only by the friend-loss forward pass, it cannot occur at
w_sup=0 regardless of any other hyperparameter choice -- confirmed
directly: none of the w_sup=0 backbones we checked (25 production
backbones plus the 5 backbones actually used by the tuning grid) showed
any sign of the collapse. We therefore did not recalibrate the sweep
backbones; doing so would have no effect.

The transductive pixel pool
------------------------------
BYOL pretraining (both the w_sup=0 and LI-BYOL variants) is self-
supervised and never uses test labels. It does, however, see test
images' pixels: every image in a fold, including that fold's held-out
test sources, is part of the pool the self-supervised loss trains on --
only the LABEL is withheld at test time, not the image itself. This
makes our pretraining transductive with respect to the unlabelled image
distribution (the encoder has adapted to the actual pixel statistics of
the test sources it will later be evaluated on), while remaining
inductive with respect to labels (no test label is ever used by anything
reported). TODO: confirm "transductive" is the term we want here and
that this framing doesn't conflict with how test-set access is described
elsewhere in the paper -- this is the first place we've named it this
way.
