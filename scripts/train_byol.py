#!/usr/bin/env python3
"""
BYOL Implementation for Radio Galaxy Classification
Training script with configurable projector modes.
Supports convnet, efficientnet-b0, resnet18, resnet50, and convnext-tiny architectures.

Projector modes:
  mlp  — Trainable MLP projector, EMA-updated with target network
  pca  — PCA projector re-fitted after each epoch (--projection-dim D for fixed D components, or 95% variance threshold if omitted)
  none — No projector; encoder output (1280-dim) fed directly into predictor
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import copy
import os
import sys as _sys
from datetime import datetime
from pathlib import Path

import json
import numpy as np
import pandas as pd
import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, KFold
from torch.utils.data import ConcatDataset, DataLoader
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from tqdm import tqdm

from suplat.data.data_samplers import BYOLSupDataset, UnlabelledBYOLDataset, weights_closest, weights_ponderate
from suplat.data.augmentations import get_augmentation
from suplat.data.pretraining_pool import pretraining_pool_indices
from suplat.models.byol_models import (
    BYOLEfficient, BYOLEfficientNetB0,
    BYOLPretrainedBackbone,
    PCAProjection, PredictionHead,
    create_resnet18_backbone,
    create_resnet50_backbone,
    create_convnext_tiny_backbone,
)
from suplat.trainer.trainer import (byol_loss, get_warmup_lr, get_supervision_weight,
                                    extract_embeddings_from_loader,
                                    extract_raw_embeddings_from_loader,
                                    vicreg_var_cov_loss, effective_rank,
                                    byol_loss_weighted)
from suplat.utils.plotting import fit_umap, plot_umap_single, plot_umap_outliers, plot_training_curves, plot_umap_scalar
from suplat.utils.class_weights import compute_sample_weights, compute_class_weights, LABEL_COLS, TIERS

# scripts/ (this file's own directory) is on sys.path[0] automatically when
# run as `python scripts/train_byol.py` -- same convention
# scripts/merge_rankme_csv.py relies on for its own scripts/-local import.
from recalibrate_bn import reset_and_enable_cumulative_bn

# Check device availability
if torch.cuda.is_available():
    print("using gpu")
else:
    print("using cpu")

# =============================================================================
# ARGUMENT PARSING
# =============================================================================
def parse_args():
    """Parse command-line arguments for BYOL training configuration"""
    ap = argparse.ArgumentParser(description="BYOL training with configurable projector modes")

    # Random seed
    ap.add_argument("--training-seed", type=int, default=42,
                    help="Random seed for model training and reproducibility (default: 42)")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="Random seed for data split (if default (None), uses --training-seed)")
    ap.add_argument("--cross-val", action="store_true", default=False,
                    help="Run 5-fold cross-validation instead of a single 70/30 train/test split")
    ap.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3, 4],
                    help="With --cross-val, train/write only this one fold (same KFold "
                         "split as the unrestricted run) instead of all 5 -- lets "
                         "different folds use different hyperparameters across separate "
                         "invocations. Ignored without --cross-val.")

    # Data configuration
    ap.add_argument("--data-dir", type=Path,
                    default=Path('/users/mbredber/p3_SUPLAT/data/preprocessed/lotss'),
                    help="Root directory containing images.npy and labels.npy")
    ap.add_argument("--dataset", type=str, default="LOTSS",
                    choices=["LOTSS", "MOCK"],
                    help="Dataset to use: LOTSS (real data) or MOCK (synthetic data)")

    # Label configuration
    ap.add_argument("--label-type", type=str, default="full",
                    choices=["full", "classical", "initial", "morphology", "environment", "derived"],
                    help="Label subset to use: 'full'/'all' (all 20), 'classical' (0-1: FRI, FRII), "
                        "'initial' (0-4: FRI, FRII, Hybrids, Spirals, Relaxed doubles), "
                        "'morphology' (5-15: C-curve, S-curve, Misalignment, Wings, X-shaped, Straight jets, Multiple hotspots, "
                        "Continuous jets, Banding, One-sided, Restarted), 'environment' (16-19: Cluster, Merger, Diffuse emission, Unknown), "
                        "'derived' (19-23: Compact+hybrids, Hybrid FRI/FRII, Curved FRIs, Curved FRIIs, Straight+multi hotspots)")
    ap.add_argument("--sup-label-type", type=str, default=None,
                    choices=["full", "classical", "initial", "morphology", "environment", "derived"],
                    help="Label subset used for friend-pairing supervision. "
                         "Default: same as --label-type. Allows training with one "
                         "label axis while evaluating on another.")

    # Dataset pairing strategy
    ap.add_argument("--weighting", type=str, default="closest",
                    choices=["closest", "ponderate"],
                    help="Weight function for sampling pairs: 'closest' or 'ponderate' (default: closest)")
    ap.add_argument("--class-weight-mode", type=str, default=None,
                    choices=["score", "initial", "morphology", "environment", "classical", "full"],
                    help="Upweight rare classes in L_friend: 'score' (by interest tier 1-4) "
                         "or a label-set name (inverse frequency within that set). "
                         "Default: None (uniform).")
    ap.add_argument("--class-weight-strength", type=float, default=0.0,
                    help="Magnitude of class upweighting: 0=uniform (default), 1=full tier/freq weighting. "
                         "Controls spread via w = 1 + strength*(raw_normalized - 1).")
    ap.add_argument("--f-label", type=float, default=1.0,
                    help="Fraction of training split that receives labels (default: 1.0 = fully supervised)")
    ap.add_argument("--labelled-pool-restrict-file", type=Path, default=None,
                    help="Optional path to an .npy file of dataset-level indices (e.g. "
                         "train_final_idx_f{f}.npy). When given, ONLY images in this file "
                         "ever expose their label to the supervised friend loss during "
                         "pretraining -- images that are part of the (unchanged) --f-label "
                         "stratified labelled pool but NOT in this file (e.g. an "
                         "earlystop_final split carved out of that same pool) are routed "
                         "through as pixels-only (unlabelled), exactly like test images "
                         "already are. labelled_train_idx_f{f}.npy / the embeddings "
                         "extracted for it are UNCHANGED either way -- this only restricts "
                         "which samples' labels reach the friend loss during training. "
                         "Fixes early-stop contamination: without this, a head that later "
                         "early-stops on earlystop_final sees labels this checkpoint was "
                         "already pretrained to separate. Default: None (unchanged "
                         "behaviour -- the whole --f-label pool is friend-loss-eligible).")
    ap.add_argument("--supervision-weight", type=float, default=1.0,
                    help="Weight for supervised pairing loss (default: 1.0). Only applicable if loss_mode is 'both'.")
    ap.add_argument("--supervision-weight-schedule", type=str, default="constant",
                    choices=["constant", "linear", "cosine"],
                    help="Curriculum schedule for supervision weight (default: constant)")
    ap.add_argument("--supervision-weight-start", type=float, default=0.0,
                    help="Starting supervision weight for scheduled curriculum (default: 0.0)")
    ap.add_argument("--supervision-weight-end", type=float, default=1.0,
                    help="Ending supervision weight for scheduled curriculum (default: 1.0)")

    # Data subsampling
    ap.add_argument("--subsample", type=int, default=None,
                    help="Subsample dataset to N samples (for quick testing)")

    # Augmentation
    ap.add_argument("--augmentation", type=str, default="cont",
                    choices=["quart", "cont", "quart_ext", "cont_ext", "baronperez"],
                    help="Augmentation pipeline: "
                         "'quart' (flip + quarter-turn rotation), "
                         "'cont' (flip + continuous rotation), "
                         "'quart_ext' (crop + flip + quarter-turn + noise + intensity), "
                         "'cont_ext' (crop + flip + continuous rotation + noise + intensity), "
                         "'baronperez' (tight crop + vertical-flip + full rotation + contrast jitter)")

    # Model selection
    ap.add_argument("--model-type", type=str, default="efficientnet-b0",
                    choices=["efficientnet-b0", "convnet", "resnet18", "resnet50", "convnext-tiny"],
                    help="Model architecture: 'efficientnet-b0' (EfficientNet-B0, 1280-dim), 'convnet' (custom plain CNN, 512-dim), 'resnet18' (ResNet-18, 512-dim), 'resnet50' (ResNet-50, 2048-dim), 'convnext-tiny' (ConvNeXt-Tiny, 768-dim)")

    # Training hyperparameters
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Batch size for training (default: 32)")
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="Learning rate (default: 0.0003)")
    ap.add_argument("--epochs", type=int, default=100,
                    help="Number of training epochs (default: 100)")
    # Gradient and optimization
    ap.add_argument("--lr-schedule", type=str, default="constant", choices=["constant", "step", "cosine"],
                    help="Learning rate schedule: 'constant', 'step' (step decay at 70%% of epochs, gamma=0.2), or 'cosine' (cosine annealing to 0) (default: constant)")
    ap.add_argument("--grad-clip", type=float, default=None,
                    help="Gradient clipping max norm (default: None, no clipping)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2 weight decay for Adam optimizer (default: 0.0)")
    ap.add_argument("--ema-decay", type=float, default=0.996,
                    help="EMA momentum for target network update (default: 0.996)")
    ap.add_argument("--dropout", type=float, default=0.2,
                    help="Dropout rate applied after the encoder (default: 0.2)")
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="Number of learning rate warmup epochs (default: 0)")
    ap.add_argument("--compile", action="store_true", default=False,
                    help="torch.compile the model (EfficientNet-B0 only; ~30s overhead, then faster)")
    # Projector configuration
    ap.add_argument("--projector", type=str, default="none",
                    choices=["mlp", "pca", "none"],
                    help="Projector type: 'none' (no projector, default), 'mlp' (learned MLP head), 'pca' (PCA re-fitted each epoch)")
    ap.add_argument("--pca-verbose", action="store_true", default=False,
                    help="Print PCA variance-explained and drift diagnostics each epoch (pca mode only, off by default)")
    ap.add_argument("--projection-dim", type=int, default=None,
                    help="Projection head output dimension; for pca mode, sets fixed n_components. "
                         "If omitted, pca mode uses 95%% variance threshold (default: None)")
    ap.add_argument("--hidden-dim", type=int, default=4096,
                    help="Hidden layer dimension in MLP heads (default: 4096)")

    # Output configuration
    ap.add_argument("--output-dir", type=Path,
                    default=Path('./outputs'),
                    help="Base output directory for checkpoints and embeddings")
    ap.add_argument("--run-name", type=str, default=None,
                    help="Custom run name (default: timestamp)")
    # Visualization
    ap.add_argument("--no-plot-history", action="store_true",
                    help="Disable training curve plots (enabled by default)")

    # UMAP visualization
    ap.add_argument("--no-plot-umap", action="store_true",
                    help="Disable UMAP plots (enabled by default)")
    ap.add_argument("--umap-n-neighbors", type=int, default=30,
                    help="UMAP n_neighbors parameter (default: 30)")
    ap.add_argument("--umap-min-dist", type=float, default=0.1,
                    help="UMAP min_dist parameter (default: 0.1)")
    # DataLoader workers
    ap.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1),
                    help="Number of DataLoader worker processes (default: min(4, cpu_count))")

    # METRICS
    ap.add_argument("--no-metrics", action="store_true",
                    help="Disable projection clustering metrics (enabled by default)")

    # anti-collapse regularisation (default 0.0 = off; behaviour unchanged)
    ap.add_argument("--vicreg-var-weight", type=float, default=0.0,
                    help="Weight on VICReg variance hinge (try ~25 for mlp/none projector).")
    ap.add_argument("--vicreg-cov-weight", type=float, default=0.0,
                    help="Weight on VICReg covariance penalty (try ~1 for mlp/none projector).")
    ap.add_argument("--vicreg-gamma", type=float, default=1.0,
                    help="Target per-dimension std for the VICReg variance hinge (default 1.0).")

    ap.add_argument("--no-timestamp", action="store_true", default=False,
                    help="Omit timestamp from run dir; use seed subdir instead (for reproducible paths).")

    ap.add_argument("--no-precise-bn", action="store_true", default=False,
                    help="Disable the end-of-training precise-BN recalibration step "
                         "(enabled by default -- see scripts/recalibrate_bn.py's module "
                         "docstring for why: eval-mode BatchNorm running stats can drift "
                         "away from the learned weights during training, especially at "
                         "sw>0, and the per-epoch [COLLAPSE CHECK] below never catches it "
                         "since it runs on a live train-mode batch. With this on (default), "
                         "the saved byol_model_best.pt is the AS-TRAINED checkpoint "
                         "unchanged, a SIBLING byol_model_best_preciseBN.pt is written with "
                         "recalibrated BN stats, and all data/byol/*.npy embeddings below "
                         "are extracted from the RECALIBRATED model -- eliminating this bug "
                         "for every new run by default.")

    ap.add_argument("--inductive", action="store_true", default=False,
                    help="Exclude this fold's test images (and, with "
                         "--pool-exclude-name, its own val/earlystop images too) from "
                         "everything the run fits: the LI-BYOL pretraining pool (no "
                         "test_unlab_ds_s at either ConcatDataset site), the in-script "
                         "precise-BN forward pass, and the diagnostic PCA fit. Requires "
                         "--cross-val; --fold is optional -- with --fold, inductive mode "
                         "applies to that one fold; without it, every one of the 5 folds "
                         "runs inductively, each excluding only ITS OWN test/val/earlystop "
                         "images, exactly like transductive --cross-val runs every fold in "
                         "one process.")
    ap.add_argument("--pool-exclude-name", action="append", default=None,
                    help="Repeatable split-file NAME (e.g. val_idx_f1.npy, "
                         "earlystop_final_idx_f1.npy) -- NEVER a path -- resolved INSIDE "
                         "the fold loop as SPLITS_DIR/cross_val_<fi>/<name>, so every fold "
                         "excludes its OWN copy of that file, never another fold's. "
                         "Indices named this way are removed ENTIRELY from the "
                         "pretraining pool (unlike --labelled-pool-restrict-file, which "
                         "only routes non-eligible images through as pixels-only "
                         "unlabelled -- these images are neither an anchor nor a friend "
                         "nor pixels-only; they simply never enter the training "
                         "ConcatDataset). The union of every name given is excluded, per "
                         "fold. Missing for a fold about to run is a hard error, raised "
                         "before that fold trains. Only valid with --inductive (error "
                         "otherwise) -- embeddings/index files for the whole --f-label "
                         "pool are still written as before; only the TRAINING pool's "
                         "composition changes.")

    return ap.parse_args()

# =============================================================================
# CONFIGURATION
# =============================================================================
args = parse_args()

if args.projector == 'mlp' and args.projection_dim is None:
    print("ERROR: --projection-dim is required when --projector mlp", file=_sys.stderr)
    _sys.exit(1)

if args.inductive and not args.cross_val:
    print("ERROR: --inductive requires --cross-val (--fold is optional).",
          file=_sys.stderr)
    _sys.exit(1)

if args.pool_exclude_name and not args.inductive:
    print("ERROR: --pool-exclude-name requires --inductive.", file=_sys.stderr)
    _sys.exit(1)

if args.pool_exclude_name:
    import os as _os
    _bad = [n for n in args.pool_exclude_name if _os.sep in n or (_os.altsep and _os.altsep in n)]
    if _bad:
        print(f"ERROR: --pool-exclude-name must be a bare file NAME, never a path "
              f"(fold-specific paths must never be passed on the command line): {_bad}",
              file=_sys.stderr)
        _sys.exit(1)

# Model hyperparameters
BATCH_SIZE = args.batch_size
LEARNING_RATE = args.lr
NUM_EPOCHS = args.epochs
EMA_DECAY = args.ema_decay
PROJECTION_DIM = args.projection_dim
HIDDEN_DIM = args.hidden_dim
MODEL_TYPE = args.model_type

# Optimization hyperparameters
GRAD_CLIP = args.grad_clip
WEIGHT_DECAY = args.weight_decay
DROPOUT = args.dropout
LR_SCHEDULE = args.lr_schedule
WARMUP_EPOCHS = args.warmup_epochs
NUM_WORKERS = args.num_workers
PROJECTOR = args.projector
USE_COMPILE = args.compile
# Dataset configuration
DATASET_NAME = args.dataset
F_LABEL = args.f_label
LABELLED_POOL_RESTRICT_IDX = (
    np.load(args.labelled_pool_restrict_file) if args.labelled_pool_restrict_file else None
)
# POOL_EXCLUDE_NAMES is resolved to actual indices PER FOLD (never globally --
# see the --inductive fold loop), since each fold's val_idx_f1.npy/
# earlystop_final_idx_f1.npy etc. is a DIFFERENT file under that fold's own
# SPLITS_DIR/cross_val_<fi>/ subdirectory.
POOL_EXCLUDE_NAMES = args.pool_exclude_name
CLASS_WEIGHT_MODE     = args.class_weight_mode
CLASS_WEIGHT_STRENGTH = args.class_weight_strength

# Data subsampling
SUBSAMPLE_SIZE = args.subsample

# Random seed
TRAINING_SEED = args.training_seed
DATA_SEED = args.data_seed if args.data_seed is not None else TRAINING_SEED
CROSS_VAL = args.cross_val
CV_N_FOLDS = 5
INDUCTIVE = args.inductive
torch.manual_seed(TRAINING_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(TRAINING_SEED)
    torch.backends.cudnn.deterministic = True

# Force CUDA if available
if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.cuda.set_device(0)

    print(f"Using device: {device}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    torch.cuda.empty_cache()

else:
    device = torch.device('cpu')
    print("CUDA not available, using CPU")
    print("  This will be VERY slow and may crash with large batches")

use_cuda = torch.cuda.is_available()

# Set explicit output directory
OUTPUT_BASE = args.output_dir
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

_splits_subdir = str(DATA_SEED) if SUBSAMPLE_SIZE is None else f"{DATA_SEED}_ss{SUBSAMPLE_SIZE}"
SPLITS_DIR = OUTPUT_BASE.parent / 'data_splits' / _splits_subdir
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# Create run directory — include projector type to avoid collisions with train_byol.py
BYOL_RUNS_DIR = OUTPUT_BASE / 'byol_runs'
BYOL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

_timestamp = datetime.now().strftime('%Y%m%d_%H%M')
if args.run_name:
    if args.no_timestamp:
        OUTPUT_DIR = BYOL_RUNS_DIR / args.run_name / f"data_seed_{DATA_SEED}" / f"training_seed_{TRAINING_SEED}"
        if args.cross_val and args.fold is not None:
            # --fold restricts this invocation to one fold, so the aggregate
            # cv_summary.json (written across all 5 folds -- see below) isn't
            # a valid completion marker here: a sibling invocation for a
            # DIFFERENT fold under this same run_name (common when two folds
            # pick the same hyperparameter config) may have already written
            # one. Check that one fold's own checkpoint instead.
            _complete_marker = f'cross_val_{args.fold}/byol_model_best.pt'
        else:
            _complete_marker = 'cv_summary.json' if args.cross_val else 'status.json'
        if (OUTPUT_DIR / _complete_marker).exists():
            print(f"[SKIP] Run already complete ({_complete_marker} exists): {OUTPUT_DIR}")
            _sys.exit(0)
        RUN_ID = f"{args.run_name}/data_seed_{DATA_SEED}/training_seed_{TRAINING_SEED}"
    else:
        RUN_ID = f"{args.run_name}_{_timestamp}"
        _existing = sorted(BYOL_RUNS_DIR.glob(f"{args.run_name}_*"))
        if _existing:
            print(f"[SKIP] Run '{args.run_name}' already exists: {_existing[0].name}")
            _sys.exit(0)
        OUTPUT_DIR = BYOL_RUNS_DIR / RUN_ID
else:
    RUN_ID = _timestamp
    if DATASET_NAME != "LOTSS":
        RUN_ID += f"_{DATASET_NAME}"
    RUN_ID += f"_{MODEL_TYPE}_proj{PROJECTOR}_w{args.weighting}"
    RUN_ID += f"_lr{args.lr_schedule}_wd{args.weight_decay}_l{args.label_type}"
    RUN_ID += f"_ema{EMA_DECAY}"
    RUN_ID += f"_vicregvar{args.vicreg_var_weight}_cov{args.vicreg_cov_weight}_gamma{args.vicreg_gamma}"
    RUN_ID += f"_f{F_LABEL}_sw{args.supervision_weight}_swsch{args.supervision_weight_schedule}"
    if args.class_weight_mode is not None:
        RUN_ID += f"_cw{args.class_weight_mode}{args.class_weight_strength}"
    OUTPUT_DIR = BYOL_RUNS_DIR / RUN_ID

# Truncate labels based on label type
LABEL_RANGES = {
    'full':        (0, 20),
    'all':         (0, 20),
    'classical':   (0, 2),
    'initial':     (0, 5),
    'morphology':  (5, 16),
    'environment': (16, 20),
    'derived':     (19, 24),
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Create subfolders
FIGURES_DIR = OUTPUT_DIR / 'figures'
UMAP_DIR    = FIGURES_DIR / 'umap'
LOGS_DIR    = OUTPUT_DIR / 'logs'
DATA_DIR      = OUTPUT_DIR / 'data'
UMAP_DATA_DIR = DATA_DIR / 'umap'
BYOL_DIR      = DATA_DIR / 'byol'
for _d in [FIGURES_DIR, UMAP_DIR, LOGS_DIR, DATA_DIR, UMAP_DATA_DIR, BYOL_DIR]:
    _d.mkdir(exist_ok=True)

checkpoint_path = OUTPUT_DIR / 'byol_model_best.pt'

# Tee stdout to logs/byol.log (SLURM also keeps its own copy)
class _Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()
_log_file = open(LOGS_DIR / 'byol.log', 'w')
_sys.stdout = _Tee(_sys.__stdout__, _log_file)

# Write configuration log
with open(LOGS_DIR / 'configuration_log.txt', 'w') as _cfg:
    _cfg.write(f"Run: {RUN_ID}\n")
    _cfg.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    _cfg.write("=" * 50 + "\n")
    for key, val in sorted(vars(args).items()):
        _cfg.write(f"{key}: {val}\n")
label_dims = LABEL_RANGES[args.label_type][1] - LABEL_RANGES[args.label_type][0]

print(f"\n{'='*70}")
print("CONFIGURATION")
print(f"Output directory: {OUTPUT_DIR}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
print(f"{'='*70}")
print(f"Model type:     {MODEL_TYPE}")
print(f"Projector:      {PROJECTOR}")
if PROJECTOR == 'pca':
    if PROJECTION_DIM is not None:
        print(f"PCA components: {PROJECTION_DIM} (fixed, re-fitted each epoch)")
    else:
        print(f"PCA components: 95% variance threshold (re-fitted each epoch)")
elif PROJECTOR == 'mlp':
    print(f"Projection dim: {PROJECTION_DIM}")
print(f"Hidden dim:     {HIDDEN_DIM}")
print(f"Dataset:        {DATASET_NAME}")
print(f"Data dir:       {args.data_dir}")
print(f"Label type:     {args.label_type} ({label_dims} dims)")
print(f"Batch size:     {BATCH_SIZE}")
print(f"Learning rate:  {LEARNING_RATE}")
print(f"Epochs:         {NUM_EPOCHS}")
print(f"Warmup epochs:  {WARMUP_EPOCHS}")
print(f"Grad clip:      {GRAD_CLIP if GRAD_CLIP else 'None'}")
print(f"EMA decay:      {EMA_DECAY}")
print(f"Weighting:      {args.weighting}")
print(f"Class weight:   {f'mode={CLASS_WEIGHT_MODE} strength={CLASS_WEIGHT_STRENGTH}' if CLASS_WEIGHT_MODE else 'None (uniform)'}")
print(f"F_label:        {F_LABEL}")
print(f"Num workers:    {NUM_WORKERS}")
print(f"Compile:        {'enabled' if USE_COMPILE else 'disabled'}")
print(f"Device:         {device}")
if SUBSAMPLE_SIZE:
    print(f"Subsampling:    {SUBSAMPLE_SIZE} samples")
print(f"{'='*70}\n")

# =============================================================================
# DATASET LOADING
# =============================================================================

# Data paths
IMAGES_PATH = args.data_dir / 'images_filtered.npy'
LABELS_PATH = args.data_dir / 'labels_filtered.npy'

print(f"Attempting to load {DATASET_NAME} data...")
print(f"  Images: {IMAGES_PATH}")
print(f"  Labels: {LABELS_PATH}")

# Check if files exist
if not IMAGES_PATH.exists():
    raise FileNotFoundError(f"Images file not found: {IMAGES_PATH}")
if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

# Load data
images = np.load(IMAGES_PATH).astype(np.float32)/255
labels = np.load(LABELS_PATH)
labels_full = labels  # preserve all 20 columns before any label-type slicing

label_start, label_end = LABEL_RANGES[args.label_type]
if args.label_type != 'full':
    labels = labels[:, label_start:label_end]
    n_labels = label_end - label_start
    print(f"\nUsing {args.label_type} labels only (indices {label_start}-{label_end-1}, {n_labels} dimensions)")

# Validate
assert len(images) == len(labels), f"Mismatch: {len(images)} images, {len(labels)} labels"
assert images.ndim == 3, f"Expected 3D images, got {images.ndim}D: {images.shape}"
assert images.shape[1] == images.shape[2] == 89, f"Expected 89x89, got {images.shape[1:3]}"

# Subsample if requested
if SUBSAMPLE_SIZE is not None and len(images) > SUBSAMPLE_SIZE:
    print(f"\nSubsampling {SUBSAMPLE_SIZE}/{len(images)} samples")
    indices = np.random.choice(len(images), SUBSAMPLE_SIZE, replace=False)
    images = images[indices]
    labels = labels[indices]
    labels_full = labels_full[indices]

# Supervision label type (may differ from eval --label-type).
# Placed after subsample so sup_labels stays in sync with images/labels.
SUP_LABEL_TYPE = args.sup_label_type if args.sup_label_type is not None else args.label_type
sup_label_start, sup_label_end = LABEL_RANGES[SUP_LABEL_TYPE]
sup_labels = labels_full[:, sup_label_start:sup_label_end]
if SUP_LABEL_TYPE != args.label_type:
    print(f"Supervision label type: {SUP_LABEL_TYPE} "
          f"(indices {sup_label_start}-{sup_label_end-1}, "
          f"{sup_label_end - sup_label_start} dims; "
          f"eval label type remains '{args.label_type}')")

print("\nData loaded")
print(f"  Images: {images.shape} ({images.dtype})")
print(f"  Labels: {labels.shape} ({labels.dtype})")
print(f"  Range: [{images.min():.2f}, {images.max():.2f}]")

# =============================================================================
# LOSS MODE CONSTANTS
# =============================================================================
SUPERVISION_WEIGHT = args.supervision_weight
SUPERVISION_WEIGHT_SCHEDULE = args.supervision_weight_schedule
SUPERVISION_WEIGHT_START = args.supervision_weight_start
SUPERVISION_WEIGHT_END = args.supervision_weight_end
USE_CURRICULUM = SUPERVISION_WEIGHT_SCHEDULE != "constant"
# anti-collapse weights
VICREG_VAR_WEIGHT = args.vicreg_var_weight
VICREG_COV_WEIGHT = args.vicreg_cov_weight
VICREG_GAMMA      = args.vicreg_gamma
if (VICREG_VAR_WEIGHT > 0 or VICREG_COV_WEIGHT > 0) and PROJECTOR == 'pca':
    print("WARNING: VICReg weights > 0 with --projector pca. PCA outputs are already "
          "decorrelated and have descending variances; VICReg is intended for "
          "mlp/none projectors. Proceeding anyway.")

# =============================================================================
# WEIGHTING, AUGMENTATION, AND HELPER FUNCTIONS
# =============================================================================

WEIGHTING_FUNC = weights_closest if args.weighting == "closest" else weights_ponderate
byol_strong_aug = get_augmentation(args.augmentation)


def _make_dataset_loader(img_data, label_data, shuffle, drop_last=False):
    """Create a BYOLSupDataset and DataLoader for a single split."""
    df = pd.DataFrame(label_data)
    ds = BYOLSupDataset(
        tags_data=df, img_data=img_data,
        transform=byol_strong_aug, friend_transform=byol_strong_aug,
        weightfunc=WEIGHTING_FUNC,
    )
    _nw = NUM_WORKERS if use_cuda else 0
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                        num_workers=_nw, pin_memory=use_cuda, drop_last=drop_last)
    return ds, loader


def byol_collate_fn(batch):
    x1     = torch.stack([b[0] for b in batch])
    x1_aug = torch.stack([b[1] for b in batch])
    is_labelled = torch.tensor([isinstance(b[2], torch.Tensor) for b in batch], dtype=torch.bool)
    sample_weights = torch.tensor([b[3] for b in batch], dtype=torch.float32)
    if is_labelled.any():
        dummy = torch.zeros_like(batch[0][0])
        x2_friend = torch.stack([b[2] if isinstance(b[2], torch.Tensor) else dummy for b in batch])
    else:
        x2_friend = None
    return x1, x1_aug, x2_friend, is_labelled, sample_weights


def _monitor_loss_batch(fold_model, x1, x1_trans, x2_friend):
    """Fixed monitoring loss for one batch: both mode, supervision weight=1, curriculum-independent."""
    pred1_f, pred2_f, proj1_f, proj2_f = fold_model(x1, x2_friend)
    loss_friend = byol_loss(pred1_f, pred2_f, proj1_f, proj2_f)
    pred1_t, pred2_t, proj1_t, proj2_t = fold_model(x1, x1_trans)
    loss_trans = byol_loss(pred1_t, pred2_t, proj1_t, proj2_t)
    return (loss_trans + loss_friend).item()


def refit_pca(fold_model, extract_loader, device, hidden_dim, verbose=False):
    """
    Re-fit PCA projector after an epoch using the current online encoder's outputs.
    Rebuilds the predictor if the PCA output dimension changes (variance-threshold mode).
    """
    fold_model.eval()
    enc_outputs = []
    with torch.no_grad():
        for x1, _, _, _ in extract_loader:
            enc_outputs.append(fold_model.online_encoder(x1.to(device)).float().cpu())
    embeddings = torch.cat(enc_outputs, dim=0)

    old_dim = fold_model.online_projector.out_dim if fold_model.online_projector._fitted else None
    old_components = fold_model.online_projector.components_.cpu().clone() if fold_model.online_projector._fitted else None

    fold_model.online_projector.fit(embeddings)
    fold_model.online_projector.to(device)
    fold_model.target_projector = copy.deepcopy(fold_model.online_projector).to(device)
    for param in fold_model.target_projector.parameters():
        param.requires_grad = False

    new_dim = fold_model.online_projector.out_dim
    if new_dim != old_dim:
        fold_model.online_predictor = PredictionHead(
            in_dim=new_dim, hidden_dim=hidden_dim,
            out_dim=new_dim, bn_momentum=0.1,
        ).to(device)

    if verbose:
        var_exp = fold_model.online_projector.variance_explained_
        drift_str = ""
        if old_components is not None and new_dim == old_dim:
            drift = (fold_model.online_projector.components_.cpu() - old_components).norm().item()
            drift_str = f"  drift: {drift:.4f}"
        dim_str = f"  (dim: {old_dim} → {new_dim})" if new_dim != old_dim else ""
        print(f"  [PCA] Re-fitted: {new_dim} components  "
              f"var_explained: {var_exp:.1%}{drift_str}{dim_str}")

    fold_model.train()


def train_fold(train_loader, test_loader, extract_loader=None, byol_dir=None):
    """
    Train one model fold from scratch.
    extract_loader: DataLoader used to fit/re-fit PCA when PROJECTOR='pca'.
    byol_dir: directory for partial history flush; defaults to the global BYOL_DIR.
    Returns: (model, history, best_val_loss, best_epoch)
    """
    _byol_dir = byol_dir if byol_dir is not None else BYOL_DIR
    torch.manual_seed(TRAINING_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(TRAINING_SEED)

    # -------------------------------------------------------------------------
    # MODEL INITIALIZATION
    # -------------------------------------------------------------------------
    if MODEL_TYPE == "efficientnet-b0":
        fold_model = BYOLEfficientNetB0(
            projection_dim=PROJECTION_DIM,
            hidden_dim=HIDDEN_DIM,
            bn_momentum=0.1,
            feature_compression_mode=PROJECTOR,
            dropout_rate=DROPOUT,
        )
    elif MODEL_TYPE == "convnet":
        fold_model = BYOLEfficient(
            encoder_dim=512,
            projection_dim=PROJECTION_DIM,
            hidden_dim=HIDDEN_DIM,
            bn_momentum=0.1,
            feature_compression_mode=PROJECTOR,
            dropout_rate=DROPOUT,
        )
    elif MODEL_TYPE == "resnet18":
        backbone, enc_dim = create_resnet18_backbone(dropout_rate=DROPOUT)
        fold_model = BYOLPretrainedBackbone(
            backbone, encoder_dim=enc_dim,
            projection_dim=PROJECTION_DIM, hidden_dim=HIDDEN_DIM,
            bn_momentum=0.1, feature_compression_mode=PROJECTOR,
        )
    elif MODEL_TYPE == "resnet50":
        backbone, enc_dim = create_resnet50_backbone(dropout_rate=DROPOUT)
        fold_model = BYOLPretrainedBackbone(
            backbone, encoder_dim=enc_dim,
            projection_dim=PROJECTION_DIM, hidden_dim=HIDDEN_DIM,
            bn_momentum=0.1, feature_compression_mode=PROJECTOR,
        )
    elif MODEL_TYPE == "convnext-tiny":
        backbone, enc_dim = create_convnext_tiny_backbone(dropout_rate=DROPOUT)
        fold_model = BYOLPretrainedBackbone(
            backbone, encoder_dim=enc_dim,
            projection_dim=PROJECTION_DIM, hidden_dim=HIDDEN_DIM,
            bn_momentum=0.1, feature_compression_mode=PROJECTOR,
        )
    fold_model = fold_model.to(device)

    # -------------------------------------------------------------------------
    # PCA PROJECTOR SETUP (pca mode only)
    # Do an initial fit and build the predictor. If --projection-dim is given,
    # uses fixed n_components; otherwise falls back to 95% variance threshold.
    # -------------------------------------------------------------------------
    if PROJECTOR == 'pca':
        assert extract_loader is not None, "extract_loader required for pca projector"

        if PROJECTION_DIM is not None:
            fold_model.online_projector = PCAProjection(n_components=PROJECTION_DIM)
            fold_model.target_projector = PCAProjection(n_components=PROJECTION_DIM)
        else:
            fold_model.online_projector = PCAProjection(variance_threshold=0.95)
            fold_model.target_projector = PCAProjection(variance_threshold=0.95)
        fold_model = fold_model.to(device)

        # Collect encoder outputs for initial fit
        fold_model.eval()
        _enc_outputs = []
        with torch.no_grad():
            for _x1, _, _, _ in extract_loader:
                _enc_outputs.append(fold_model.online_encoder(_x1.to(device)).float().cpu())
        _embeddings = torch.cat(_enc_outputs, dim=0)

        # Fit online projector and copy to target
        fold_model.online_projector.fit(_embeddings)
        fold_model.online_projector.to(device)
        fold_model.target_projector = copy.deepcopy(fold_model.online_projector).to(device)
        for param in fold_model.target_projector.parameters():
            param.requires_grad = False

        # Build predictor now that PCA output dim is known
        pca_out_dim = fold_model.online_projector.out_dim
        fold_model.online_predictor = PredictionHead(
            in_dim=pca_out_dim, hidden_dim=HIDDEN_DIM,
            out_dim=pca_out_dim, bn_momentum=0.1,
        ).to(device)

        fold_model.train()
        if args.pca_verbose:
            var_exp = fold_model.online_projector.variance_explained_
            print(f"PCA fitted (initial): {pca_out_dim} components  var_explained: {var_exp:.1%}")
        else:
            print(f"PCA fitted (initial): {pca_out_dim} components")

    if USE_COMPILE and MODEL_TYPE in ("efficientnet-b0", "resnet18", "resnet50", "convnext-tiny"):
        print("Compiling model with torch.compile() ...")
        fold_model = torch.compile(fold_model, backend="aot_eager", dynamic=True)

    total_params = sum(p.numel() for p in fold_model.parameters())
    trainable_params = sum(p.numel() for p in fold_model.parameters() if p.requires_grad)
    print("\nInitializing model...")
    print(f"{'='*70}")
    print(f"MODEL ARCHITECTURE ({MODEL_TYPE.upper()})")
    print(f"{'='*70}")
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    _enc_dim_map = {"efficientnet-b0": 1280, "resnet18": 512, "resnet50": 2048, "convnext-tiny": 768}
    _enc_dim = _enc_dim_map.get(MODEL_TYPE, 512)
    print(f"Encoder output:       {_enc_dim}-dim representation")
    if PROJECTOR == 'mlp':
        print(f"Projector:            MLP -> {PROJECTION_DIM}-dim projection")
        print(f"Predictor output:     {PROJECTION_DIM}-dim prediction")
    elif PROJECTOR == 'pca':
        if PROJECTION_DIM is not None:
            print(f"Projector:            PCA (fixed {PROJECTION_DIM} components, re-fitted each epoch)")
        else:
            print(f"Projector:            PCA (95% variance threshold, re-fitted each epoch)")
        print(f"Predictor output:     {pca_out_dim}-dim prediction (initial)")
    else:
        print("Projector:            none (encoder -> predictor directly)")
        print(f"Predictor output:     {_enc_dim}-dim prediction")
    print(f"{'='*70}\n")

    if use_cuda:
        print(f"GPU Memory allocated: {torch.cuda.memory_allocated()/1024**2:.0f} MB")
        print(f"GPU Memory reserved: {torch.cuda.memory_reserved()/1024**2:.0f} MB")

    # -------------------------------------------------------------------------
    # OPTIMIZER AND SCHEDULER
    # -------------------------------------------------------------------------
    optimizer = torch.optim.Adam(fold_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    _sched_epochs = max(NUM_EPOCHS - WARMUP_EPOCHS, 1)
    if LR_SCHEDULE == "step":
        milestone = int(0.7 * _sched_epochs)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[milestone], gamma=0.2)
    elif LR_SCHEDULE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=_sched_epochs, eta_min=0)
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

    print(f"Optimizer: Adam (lr={LEARNING_RATE})")
    if LR_SCHEDULE == "step":
        print(f"Scheduler: step (milestone={int(0.7*_sched_epochs)} epochs, gamma=0.2)")
    elif LR_SCHEDULE == "cosine":
        print(f"Scheduler: cosine (T_max={_sched_epochs} epochs, eta_min=0)")
    else:
        print(f"Scheduler: constant")
    if WARMUP_EPOCHS > 0:
        print(f"Warmup: {WARMUP_EPOCHS} epochs")
    if GRAD_CLIP:
        print(f"Gradient clipping: max_norm={GRAD_CLIP}")
    print("Loss: BYOL symmetric MSE")

    _compute_val = test_loader is not None and F_LABEL > 0 and SUPERVISION_WEIGHT > 0

    history = {
        'train_loss': [],
        'train_aug_loss': [],
        'train_friend_loss': [],
        'train_vic_var': [],
        'train_vic_cov': [],
        'effective_rank': [],         # RankMe diagnostic
        'monitor_val_loss': [],
        'lr': [],
        'supervision_schedule': [],
    }
    if _compute_val:
        history['val_friend_loss'] = []

    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0

    print(f"\n{'='*70}")
    print("STARTING TRAINING")
    print(f"{'='*70}\n")

    for epoch in range(NUM_EPOCHS):
        # -------------------------------------------------------------------
        # LEARNING RATE WARMUP
        # -------------------------------------------------------------------
        if epoch < WARMUP_EPOCHS:
            current_lr = get_warmup_lr(epoch, LEARNING_RATE, WARMUP_EPOCHS)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

        current_ema_decay = EMA_DECAY

        # -------------------------------------------------------------------
        # SUPERVISION WEIGHT AND PAIRING PROB SCHEDULING
        # -------------------------------------------------------------------
        current_supervision_weight = get_supervision_weight(
            epoch, NUM_EPOCHS,
            schedule=SUPERVISION_WEIGHT_SCHEDULE,
            base_weight=SUPERVISION_WEIGHT,
            start_weight=SUPERVISION_WEIGHT_START,
            end_weight=SUPERVISION_WEIGHT_END,
        )
        # -------------------------------------------------------------------
        # TRAIN
        # -------------------------------------------------------------------
        fold_model.train()
        train_loss = 0.0
        train_aug_loss = 0.0
        train_friend_loss = 0.0
        train_friend_batches = 0
        train_vic_var = 0.0
        train_vic_cov = 0.0
        _rank_buffer = []             # accumulate online projections for RankMe

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for x1, x1_aug, x2_friend, is_labelled, sample_weights_batch in pbar:
            x1, x1_aug = x1.to(device), x1_aug.to(device)

            # L_aug: ALL samples
            # also retrieve the online projections (oproj*) for regularisation
            pred1_t, pred2_t, proj1_t, proj2_t, oproj1_t, oproj2_t = fold_model(
                x1, x1_aug, return_online_proj=True)
            loss_trans = byol_loss(pred1_t, pred2_t, proj1_t, proj2_t)
            loss = loss_trans

            # L_friend: labelled samples only
            if x2_friend is not None and is_labelled.sum() >= 8 and current_supervision_weight > 0:
                x1_lab = x1[is_labelled.to(device)]
                x2_lab = x2_friend[is_labelled].to(device)
                pred1_f, pred2_f, proj1_f, proj2_f = fold_model(x1_lab, x2_lab)
                if CLASS_WEIGHT_MODE is not None:
                    _tw = sample_weights_batch[is_labelled].to(device)
                    _tw = _tw / _tw.mean().clamp(min=1e-6)  # re-normalise per batch: E[w]=1
                    loss_friend = byol_loss_weighted(pred1_f, pred2_f, proj1_f, proj2_f, _tw)
                else:
                    loss_friend = byol_loss(pred1_f, pred2_f, proj1_f, proj2_f)
                loss = (loss_trans + current_supervision_weight * loss_friend) / (1 + current_supervision_weight)
                train_friend_loss += loss_friend.item()
                train_friend_batches += 1

            # anti-collapse term, added OUTSIDE the (1+sw) normalisation so
            # its strength does not shrink as the supervision weight grows.
            if VICREG_VAR_WEIGHT > 0 or VICREG_COV_WEIGHT > 0:
                _v1, _c1 = vicreg_var_cov_loss(oproj1_t, gamma=VICREG_GAMMA)
                _v2, _c2 = vicreg_var_cov_loss(oproj2_t, gamma=VICREG_GAMMA)
                _vic_var = 0.5 * (_v1 + _v2)
                _vic_cov = 0.5 * (_c1 + _c2)
                loss = loss + VICREG_VAR_WEIGHT * _vic_var + VICREG_COV_WEIGHT * _vic_cov
                train_vic_var += _vic_var.item()
                train_vic_cov += _vic_cov.item()

            # accumulate projections for the per-epoch RankMe metric
            if len(_rank_buffer) * x1.size(0) < 4096:
                _rank_buffer.append(oproj1_t.detach().float().cpu())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if GRAD_CLIP:
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(), GRAD_CLIP)
            optimizer.step()

            fold_model.update_target_network(momentum=current_ema_decay)

            train_loss += loss.item()
            train_aug_loss += loss_trans.item()
            pbar.set_postfix({'aug': f'{loss_trans.item():.4f}'})

        avg_train_loss = train_loss / len(train_loader)
        avg_train_aug_loss = train_aug_loss / len(train_loader)
        avg_train_friend_loss = train_friend_loss / train_friend_batches if train_friend_batches > 0 else 0.0
        # epoch means + RankMe effective rank of the online projections
        avg_vic_var = train_vic_var / len(train_loader)
        avg_vic_cov = train_vic_cov / len(train_loader)
        epoch_rank = (effective_rank(torch.cat(_rank_buffer, dim=0))
                      if _rank_buffer else float('nan'))

        # -------------------------------------------------------------------
        # PCA RE-FIT (pca mode only): update projector with current encoder
        # -------------------------------------------------------------------
        if PROJECTOR == 'pca':
            refit_pca(fold_model, extract_loader, device, hidden_dim=HIDDEN_DIM, verbose=args.pca_verbose)

        # -------------------------------------------------------------------
        # VALIDATION
        # -------------------------------------------------------------------
        if _compute_val:
            fold_model.eval()
            val_friend_loss = 0.0
            monitor_loss = 0.0

            with torch.no_grad():
                for x1, _x1_trans, x2_friend, _ in test_loader:
                    x1 = x1.to(device)
                    x2_friend = x2_friend.to(device)
                    pred1_f, pred2_f, proj1_f, proj2_f = fold_model(x1, x2_friend)
                    val_friend_loss += byol_loss(pred1_f, pred2_f, proj1_f, proj2_f).item()

                    if USE_CURRICULUM:
                        x1_trans = _x1_trans.to(device)
                        monitor_loss += _monitor_loss_batch(fold_model, x1, x1_trans, x2_friend)

            avg_val_friend_loss = val_friend_loss / len(test_loader)
            avg_monitor_loss = monitor_loss / len(test_loader) if USE_CURRICULUM else None
            best_val_loss = avg_val_friend_loss

        else:
            avg_val_friend_loss = 0.0
            avg_monitor_loss = None
            best_val_loss = avg_train_aug_loss

        # Test images are in the training pool — always keep last epoch as best
        best_model_state = {k: v.cpu().clone() for k, v in fold_model.state_dict().items()}
        best_epoch = epoch + 1

        # -------------------------------------------------------------------
        # LOGGING
        # -------------------------------------------------------------------
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_loss)
        history['train_aug_loss'].append(avg_train_aug_loss)
        history['train_friend_loss'].append(avg_train_friend_loss)
        history['train_vic_var'].append(avg_vic_var)
        history['train_vic_cov'].append(avg_vic_cov)
        history['effective_rank'].append(epoch_rank)
        history['monitor_val_loss'].append(avg_monitor_loss)
        history['lr'].append(current_lr)
        history['supervision_schedule'].append(current_supervision_weight)
        if _compute_val:
            history['val_friend_loss'].append(avg_val_friend_loss)

        # Incremental flush — survives OOM / walltime kills
        if (epoch + 1) % 10 == 0 or (epoch + 1) == NUM_EPOCHS:
            with open(_byol_dir / 'training_history_partial.json', 'w') as _fh:
                json.dump(
                    {k: [float(x) if x is not None else None for x in v]
                     for k, v in history.items()},
                    _fh,
                )

        sup_str = f" | sup: {current_supervision_weight:.3f}"
        mon_str = f" | mon: {avg_monitor_loss:.4f}" if USE_CURRICULUM else ""
        _loss_str = f"t_aug: {avg_train_aug_loss:.4f}"
        if avg_train_friend_loss > 0 and _compute_val:
            _loss_str += f"  t_fri: {avg_train_friend_loss:.4f}  v_fri: {avg_val_friend_loss:.4f}"
        # append VICReg means + RankMe to the per-epoch log line
        _vic_str = (f" | vic_var: {avg_vic_var:.4f} vic_cov: {avg_vic_cov:.4f}"
                    if (VICREG_VAR_WEIGHT > 0 or VICREG_COV_WEIGHT > 0) else "")
        _rank_str = f" | rank: {epoch_rank:.1f}" if epoch_rank == epoch_rank else ""
        print(f"Epoch {epoch+1:>4}/{NUM_EPOCHS} | {_loss_str}{mon_str} | lr: {current_lr:.2e}{sup_str}{_vic_str}{_rank_str}")

        if epoch >= WARMUP_EPOCHS:
            scheduler.step()

    print(f"{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")
    loss_label = "Best monitor loss" if USE_CURRICULUM else "Best self-supervised val loss"
    print(f"{loss_label}: {best_val_loss:.4f}")
    print(f"{'='*70}\n")

    fold_model.load_state_dict(best_model_state)
    return fold_model, history, best_val_loss, best_epoch


def evaluate_test(eval_model, test_loader_ref):
    """Evaluate eval_model on held-out test set. Returns avg test loss."""
    final_sup_weight = get_supervision_weight(
        NUM_EPOCHS - 1, NUM_EPOCHS,
        schedule=SUPERVISION_WEIGHT_SCHEDULE,
        base_weight=SUPERVISION_WEIGHT,
        start_weight=SUPERVISION_WEIGHT_START,
        end_weight=SUPERVISION_WEIGHT_END,
    )
    eval_model.eval()
    test_loss_total = 0.0
    with torch.no_grad():
        for x1, x1_trans, x2_friend, _ in tqdm(test_loader_ref, desc="Test"):
            x1, x1_trans, x2_friend = x1.to(device), x1_trans.to(device), x2_friend.to(device)
            pred1_f, pred2_f, proj1_f, proj2_f = eval_model(x1, x2_friend)
            loss_friend = byol_loss(pred1_f, pred2_f, proj1_f, proj2_f)
            pred1_t, pred2_t, proj1_t, proj2_t = eval_model(x1, x1_trans)
            loss_trans = byol_loss(pred1_t, pred2_t, proj1_t, proj2_t)
            test_loss_total += ((loss_trans + final_sup_weight * loss_friend)
                                / (1 + final_sup_weight)).item()
    return test_loss_total / len(test_loader_ref)


# =============================================================================
# DATA SPLIT, DATASETS, LOADERS, AND TRAINING
# =============================================================================

TRAIN_RATIO, TEST_RATIO = 0.70, 0.30

np.random.seed(DATA_SEED)

_f_str = str(F_LABEL).rstrip('0').rstrip('.') if '.' in str(F_LABEL) else str(int(F_LABEL))

def _build_split_datasets_and_loaders(train_idx, test_idx, nw, pool_exclude_idx=None):
    """
    Given pre-determined train/test index arrays, build all datasets, data loaders,
    apply the labelled/unlabelled mask and class-weight logic, and save split index files
    to splits_dir.  Returns a dict with keys needed for training and downstream.

    pool_exclude_idx: dataset-level indices (already resolved by the caller
    for THIS fold -- see POOL_EXCLUDE_NAMES/--pool-exclude-name) to remove
    entirely from the pretraining pool. None for the non-CV path (which
    --inductive never reaches) and for CV folds with no --pool-exclude-name.
    """
    train_images_s = images[train_idx]
    train_labels_s = labels[train_idx]
    test_images_s  = images[test_idx]
    test_labels_s  = labels[test_idx]

    # Labelled subset via stratified sampling
    if F_LABEL == 0.0:
        labelled_mask = np.zeros(len(train_idx), dtype=bool)
    elif F_LABEL >= 1.0:
        labelled_mask = np.ones(len(train_idx), dtype=bool)
    else:
        strat_key = np.argmax(train_labels_s[:, :min(5, train_labels_s.shape[1])], axis=1)
        n_lab = max(2, int(round(F_LABEL * len(train_idx))))
        try:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n_lab, random_state=DATA_SEED)
            lab_rel, _ = next(sss.split(train_images_s, strat_key))
        except ValueError:
            print("Stratification failed, falling back to random selection")
            lab_rel = np.random.choice(len(train_idx), n_lab, replace=False)
        labelled_mask = np.zeros(len(train_idx), dtype=bool)
        labelled_mask[lab_rel] = True

    lab_images_s   = train_images_s[labelled_mask]
    lab_labels_s   = train_labels_s[labelled_mask]
    sup_lab_labels_s = sup_labels[train_idx][labelled_mask]
    assert len(sup_lab_labels_s) == len(lab_labels_s)
    unlab_images_s = train_images_s[~labelled_mask]
    lab_train_idx  = train_idx[labelled_mask]
    unlab_train_idx = train_idx[~labelled_mask]

    print(f"  Train split: {len(train_idx)} "
          f"({len(lab_images_s)} labelled, {len(unlab_images_s)} unlabelled train)")
    print(f"  Test:  {len(test_images_s)}")

    # Datasets
    train_unlab_ds_s = UnlabelledBYOLDataset(unlab_images_s, transform=byol_strong_aug)

    if len(lab_images_s) > 0:
        lab_df_s = pd.DataFrame(sup_lab_labels_s)
        train_lab_ds_s = BYOLSupDataset(tags_data=lab_df_s, img_data=lab_images_s,
                                        transform=byol_strong_aug, friend_transform=byol_strong_aug,
                                        weightfunc=WEIGHTING_FUNC)
        _train_combined_s = ConcatDataset([train_lab_ds_s, train_unlab_ds_s])
        train_extract_loader_s = DataLoader(train_lab_ds_s, batch_size=BATCH_SIZE, shuffle=False,
                                            num_workers=nw, pin_memory=use_cuda)
    else:
        train_lab_ds_s = None
        _train_combined_s = train_unlab_ds_s
        train_extract_loader_s = DataLoader(train_unlab_ds_s, batch_size=BATCH_SIZE, shuffle=False,
                                            num_workers=nw, pin_memory=use_cuda)

    # Test images enter the BYOL training pool by default regardless of
    # F_LABEL or supervision_weight; --inductive excludes them so this
    # fold's test images never feed anything fitted during pretraining.
    test_unlab_ds_s = UnlabelledBYOLDataset(test_images_s, transform=byol_strong_aug)
    if not INDUCTIVE:
        _train_combined_s = ConcatDataset([_train_combined_s, test_unlab_ds_s])

    # precompute per-sample weights and attach to the labelled dataset.
    if CLASS_WEIGHT_MODE is not None and train_lab_ds_s is not None and F_LABEL > 0:
        _lab_full_s = labels_full[train_idx][labelled_mask]
        print(f'  Class-weight mode={CLASS_WEIGHT_MODE} strength={CLASS_WEIGHT_STRENGTH}')
        if CLASS_WEIGHT_MODE == 'score':
            _sw = compute_sample_weights(_lab_full_s, 'score', CLASS_WEIGHT_STRENGTH)
            train_lab_ds_s.sample_weights = _sw
            _raw = np.ones(len(_lab_full_s), dtype=np.float32)
            for _sv, _cols in reversed(TIERS):
                _ci = [LABEL_COLS.index(c) for c in _cols]
                _raw[_lab_full_s[:, _ci].any(axis=1)] = float(_sv)
            for _sv in [1, 2, 3, 4]:
                _n = int((_raw == _sv).sum())
                _w = float((1.0 + CLASS_WEIGHT_STRENGTH * (_sv / _raw.mean() - 1.0)))
                print(f'    tier{_sv}: n={_n}  effective_weight={_w:.3f}')
        else:
            _alpha = compute_class_weights(_lab_full_s, CLASS_WEIGHT_MODE, CLASS_WEIGHT_STRENGTH)
            _pos = _lab_full_s.astype(np.float32)
            _set_mask = (_alpha > 0).astype(np.float32)
            _in_set_pos = (_pos * _set_mask).sum(axis=1).clip(min=1)
            _raw = (_pos * _alpha).sum(axis=1) / _in_set_pos
            _sw = (_raw / np.clip(_raw.mean(), 1e-6, None)).astype(np.float32)
            train_lab_ds_s.sample_weights = _sw
            _nz = _alpha[_alpha > 0]
            print(f'    alpha stats: min={_nz.min():.3f}  max={_nz.max():.3f}')
            print(f'    sample_weight: min={_sw.min():.3f}  max={_sw.max():.3f}  mean={_sw.mean():.3f}')
    elif CLASS_WEIGHT_MODE is not None and F_LABEL == 0.0:
        print("WARNING: --class-weight-mode has no effect when F_LABEL=0 (no labelled samples).")

    # ── restrict which labelled images' LABEL reaches the supervised friend
    #    loss during PRETRAINING (nested-CV "final" retrain fix -- see
    #    --labelled-pool-restrict-file help: without this, earlystop_final
    #    images -- a subset of this same --f-label pool -- are fully label-
    #    exposed here, so a head that later early-stops on earlystop_final
    #    sees labels the checkpoint already learned to separate). Does NOT
    #    change labelled_train_idx_f{f}.npy or train_extract_loader_s's rows
    #    -- those still cover the WHOLE --f-label pool, unchanged -- only
    #    the TRAINING loader's composition changes. ─────────────────────────
    friend_eligible = None
    if LABELLED_POOL_RESTRICT_IDX is not None and train_lab_ds_s is not None:
        friend_eligible = np.isin(lab_train_idx, LABELLED_POOL_RESTRICT_IDX)
        n_excluded = int((~friend_eligible).sum())
        print(f"  Friend-loss-eligible (labelled-pool-restrict): "
              f"{int(friend_eligible.sum())}/{len(friend_eligible)} "
              f"({n_excluded} routed through as pixels-only unlabelled)")

    # ── --pool-exclude-name (--inductive only): remove these dataset-level
    #    indices (e.g. val_idx_f1.npy, earlystop_final_idx_f1.npy) ENTIRELY
    #    from the training pool -- unlike the restrict-file block above,
    #    which still routes non-eligible images through as pixels-only
    #    unlabelled, an excluded image here is neither an anchor, nor a
    #    friend, nor pixels-only; it simply never enters the training
    #    ConcatDataset. train_extract_loader_s/unlab_extract_loader_s (built
    #    from the UNFILTERED train_lab_ds_s/train_unlab_ds_s above) are
    #    untouched -- embeddings/index files for the whole --f-label pool
    #    are still written as before; scoring needs val/earlystop
    #    embeddings too. ───────────────────────────────────────────────────
    pool_keep_lab = np.ones(len(lab_train_idx), dtype=bool)
    pool_keep_unlab = np.ones(len(unlab_train_idx), dtype=bool)
    if pool_exclude_idx is not None:
        pool_keep_lab = ~np.isin(lab_train_idx, pool_exclude_idx)
        pool_keep_unlab = ~np.isin(unlab_train_idx, pool_exclude_idx)
        n_excluded_in_train = int(np.isin(train_idx, pool_exclude_idx).sum())
        n_outside_train = len(pool_exclude_idx) - int(np.isin(pool_exclude_idx, train_idx).sum())
        print(f"  Pool-exclude (--pool-exclude-name): {n_excluded_in_train}/{len(train_idx)} "
              f"train images removed entirely from the pretraining pool.")
        if n_outside_train > 0:
            print(f"  WARNING: --pool-exclude-name contains {n_outside_train} index/indices "
                  f"not present in this fold's train_idx (e.g. test-fold or invalid) -- "
                  f"these have no effect on the pool.")

    _friend_mask_rebuild = friend_eligible is not None and (~friend_eligible).any()
    _pool_exclude_rebuild = pool_exclude_idx is not None and (
        (~pool_keep_lab).any() or (~pool_keep_unlab).any())
    if _friend_mask_rebuild or _pool_exclude_rebuild:
        _friend_eligible_eff = friend_eligible if friend_eligible is not None \
            else np.ones(len(lab_train_idx), dtype=bool)
        _friend_mask = _friend_eligible_eff & pool_keep_lab
        _pixels_only_mask = (~_friend_eligible_eff) & pool_keep_lab

        _parts = []
        if _friend_mask.any():
            lab_df_eligible = pd.DataFrame(sup_lab_labels_s[_friend_mask])
            train_lab_ds_for_loss = BYOLSupDataset(
                tags_data=lab_df_eligible, img_data=lab_images_s[_friend_mask],
                transform=byol_strong_aug, friend_transform=byol_strong_aug,
                weightfunc=WEIGHTING_FUNC)
            if getattr(train_lab_ds_s, "sample_weights", None) is not None:
                train_lab_ds_for_loss.sample_weights = train_lab_ds_s.sample_weights[_friend_mask]
            _parts.append(train_lab_ds_for_loss)
        if _pixels_only_mask.any():
            _parts.append(UnlabelledBYOLDataset(
                lab_images_s[_pixels_only_mask], transform=byol_strong_aug))
        if pool_keep_unlab.any():
            _parts.append(UnlabelledBYOLDataset(
                unlab_images_s[pool_keep_unlab], transform=byol_strong_aug))
        if not INDUCTIVE:
            _parts.append(test_unlab_ds_s)
        _train_combined_s = ConcatDataset(_parts)

    # Dataset-level indices making up the pool above, in the exact stacking
    # order of whichever ConcatDataset branch above is live (see
    # suplat.data.pretraining_pool.pretraining_pool_indices's docstring).
    pool_idx = pretraining_pool_indices(
        lab_train_idx, unlab_train_idx, test_idx,
        friend_eligible=friend_eligible, inductive=INDUCTIVE, exclude_idx=pool_exclude_idx)
    assert len(pool_idx) == len(_train_combined_s), (
        f"pretraining pool bookkeeping mismatch: pool_idx has {len(pool_idx)} entries "
        f"but _train_combined_s has {len(_train_combined_s)}")
    if INDUCTIVE:
        assert np.intersect1d(pool_idx, test_idx).size == 0, (
            "inductive pretraining pool must not contain any test-fold index")
    if pool_exclude_idx is not None:
        assert np.intersect1d(pool_idx, pool_exclude_idx).size == 0, (
            "pretraining pool must not contain any --pool-exclude-name index")
        assert len(pool_idx) == len(train_idx) - n_excluded_in_train, (
            f"pool size {len(pool_idx)} != len(train_idx) ({len(train_idx)}) - "
            f"excluded-in-train_idx ({n_excluded_in_train})")
    print(f"  LI-BYOL pretraining pool: {len(pool_idx)} images "
          f"(test images {'EXCLUDED (--inductive)' if INDUCTIVE else 'included'})")

    train_loader_s = DataLoader(_train_combined_s, batch_size=BATCH_SIZE, shuffle=True,
                                drop_last=True, num_workers=nw, pin_memory=use_cuda,
                                collate_fn=byol_collate_fn)
    unlab_extract_loader_s = DataLoader(train_unlab_ds_s, batch_size=BATCH_SIZE, shuffle=False,
                                        num_workers=nw, pin_memory=use_cuda)
    pca_fit_loader_s = DataLoader(_train_combined_s, batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=nw, pin_memory=use_cuda,
                                  collate_fn=byol_collate_fn)
    _, test_loader_s = _make_dataset_loader(test_images_s, test_labels_s,
                                            shuffle=False, drop_last=USE_COMPILE)

    # Downstream train data is labelled-only if any labelled samples exist
    if len(lab_images_s) > 0:
        dl_train_images = lab_images_s
        dl_train_labels = lab_labels_s
        dl_train_idx    = lab_train_idx
    else:
        dl_train_images = train_images_s
        dl_train_labels = train_labels_s
        dl_train_idx    = train_idx

    return dict(
        train_loader=train_loader_s,
        test_loader=test_loader_s,
        pca_fit_loader=pca_fit_loader_s,
        train_extract_loader=train_extract_loader_s,
        unlab_extract_loader=unlab_extract_loader_s,
        train_images=dl_train_images,
        train_labels=dl_train_labels,
        train_idx=dl_train_idx,
        test_images=test_images_s,
        test_labels=test_labels_s,
        test_idx=test_idx,
        labelled_images=lab_images_s,
        unlabelled_images=unlab_images_s,
        labelled_train_idx=lab_train_idx,
        unlabelled_train_idx=unlab_train_idx,
        pretrain_pool_index=pool_idx,
    )


def _save_or_verify_split(path, array):
    """Write a split index file, or verify it matches if one already exists.

    Split files are shared across every run at a given data-seed (see
    SPLITS_DIR), so concurrent sweep configs must never silently clobber
    each other's splits with a different result — if a file is already
    there, the newly computed split must be identical to it.
    """
    if path.exists():
        existing = np.load(path)
        assert np.array_equal(existing, array), (
            f"Existing split file {path} does not match the newly computed "
            f"split (shapes {existing.shape} vs {array.shape}). Refusing to "
            f"overwrite — this would mean two runs disagree on the data split."
        )
    else:
        np.save(path, array)


_nw = NUM_WORKERS if use_cuda else 0
print("\nCreating datasets...")
print(f"  Augmentation: {args.augmentation}")

if not CROSS_VAL:
    # =========================================================================
    # SINGLE 70/30 TRAIN/TEST SPLIT (default behaviour)
    # =========================================================================
    all_idx = np.arange(len(images))
    print(f"\nSplitting data ({TRAIN_RATIO:.0%}/{TEST_RATIO:.0%})...")
    train_idx, test_idx = train_test_split(all_idx, test_size=TEST_RATIO, random_state=DATA_SEED)

    _split = _build_split_datasets_and_loaders(train_idx, test_idx, _nw)

    _save_or_verify_split(SPLITS_DIR / 'train_idx.npy', train_idx)
    _save_or_verify_split(SPLITS_DIR / 'test_idx.npy',  test_idx)
    _save_or_verify_split(SPLITS_DIR / f'labelled_train_idx_f{_f_str}.npy',   _split['labelled_train_idx'])
    _save_or_verify_split(SPLITS_DIR / f'unlabelled_train_idx_f{_f_str}.npy', _split['unlabelled_train_idx'])

    # Expose globals expected by the downstream loop (non-CV path only)
    train_images         = _split['train_images']
    train_labels         = _split['train_labels']
    train_idx            = _split['train_idx']
    test_images          = _split['test_images']
    test_labels          = _split['test_labels']
    test_idx             = _split['test_idx']
    labelled_images      = _split['labelled_images']
    unlabelled_images    = _split['unlabelled_images']
    unlabelled_train_idx = _split['unlabelled_train_idx']
    pretrain_pool_index  = _split['pretrain_pool_index']
    train_extract_loader = _split['train_extract_loader']
    unlab_extract_loader = _split['unlab_extract_loader']
    train_loader         = _split['train_loader']
    test_loader          = _split['test_loader']
    pca_fit_loader       = _split['pca_fit_loader']

    print(f"\n{'='*70}")
    print("DATA LOADED")
    print(f"{'='*70}")
    print(f"Train: {len(train_loader)} batches x {BATCH_SIZE}")
    print(f"Test:  {len(test_loader)} batches x {BATCH_SIZE}")
    print(f"{'='*70}\n")

    x1, x1_aug, x2_friend, is_labelled, _ = next(iter(train_loader))
    print(f"Test batch: {x1.shape}, {x1_aug.shape}")
    print(f"  Labelled fraction: {is_labelled.float().mean():.2f}")

    model, history, best_val_loss, best_epoch = train_fold(
        train_loader, test_loader, extract_loader=pca_fit_loader)

    print("\nEvaluating on TEST set...")
    avg_test_loss = evaluate_test(model, test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}  Best Val: {best_val_loss:.4f}")

    # =============================================================================
    # DOWNSTREAM: per-model loop
    # =============================================================================

    _items = [{'fold_idx': None, 'model': model, 'history': history,
               'best_val_loss': best_val_loss, 'best_epoch': best_epoch,
               'avg_test_loss': avg_test_loss,
               'train_extract_loader': train_extract_loader,
               'train_labels': train_labels, 'train_idx': train_idx,
               'train_images': train_images,
               'test_images': test_images, 'test_labels': test_labels,
               'test_idx': test_idx, 'labelled_images': labelled_images,
               'unlabelled_images': unlabelled_images,
               'unlabelled_train_idx': unlabelled_train_idx,
               'pretrain_pool_index': pretrain_pool_index,
               'pool_exclude_resolved_paths': [],
               'unlab_extract_loader': unlab_extract_loader}]

else:
    # =========================================================================
    # 5-FOLD CROSS-VALIDATION
    # =========================================================================
    all_idx = np.arange(len(images))
    kf = KFold(n_splits=CV_N_FOLDS, shuffle=True, random_state=DATA_SEED)
    _items = []

    for _fi, (_fold_train_idx, _fold_test_idx) in enumerate(kf.split(all_idx)):
        if args.fold is not None and _fi != args.fold:
            continue
        print(f"\n{'='*70}")
        print(f"CROSS-VALIDATION FOLD {_fi + 1}/{CV_N_FOLDS}")
        print(f"{'='*70}")

        # --pool-exclude-name is a bare file NAME (validated above, never a
        # path) resolved HERE, per fold, as THIS fold's own
        # SPLITS_DIR/cross_val_<fi>/<name> -- so --fold omitted (all 5
        # folds, one process) correctly reads each fold's OWN val/earlystop
        # file, never fold 0's reused across every fold. Pre-existing
        # artefacts from make_val_split_cv.py/make_earlystop_splits_cv.py
        # (not written by this script) -- missing is a hard error, raised
        # before this fold does anything else.
        _fold_pool_exclude_idx = None
        _fold_pool_exclude_paths = []
        if POOL_EXCLUDE_NAMES:
            _fold_exclude_dir = SPLITS_DIR / f'cross_val_{_fi}'
            _exclude_parts = []
            for _name in POOL_EXCLUDE_NAMES:
                _p = _fold_exclude_dir / _name
                if not _p.exists():
                    print(f"ERROR: --pool-exclude-name {_name!r} not found for fold {_fi}: "
                          f"{_p}", file=_sys.stderr)
                    _sys.exit(1)
                _exclude_parts.append(np.load(_p))
                _fold_pool_exclude_paths.append(str(_p))
            _fold_pool_exclude_idx = np.unique(np.concatenate(_exclude_parts))

        _split = _build_split_datasets_and_loaders(
            _fold_train_idx, _fold_test_idx, _nw, pool_exclude_idx=_fold_pool_exclude_idx)

        # Create per-fold output subdirectory tree
        _fold_out_dir       = OUTPUT_DIR / f'cross_val_{_fi}'
        _fold_figures_dir   = _fold_out_dir / 'figures'
        _fold_umap_dir      = _fold_figures_dir / 'umap'
        _fold_data_dir      = _fold_out_dir / 'data'
        _fold_byol_dir      = _fold_data_dir / 'byol'
        _fold_umap_data_dir = _fold_data_dir / 'umap'
        for _d in [_fold_figures_dir, _fold_umap_dir, _fold_data_dir,
                   _fold_byol_dir, _fold_umap_data_dir]:
            _d.mkdir(parents=True, exist_ok=True)

        # Save fold-specific split indices
        _fold_splits_dir = SPLITS_DIR / f'cross_val_{_fi}'
        _fold_splits_dir.mkdir(exist_ok=True)
        _save_or_verify_split(_fold_splits_dir / 'train_idx.npy', _fold_train_idx)
        _save_or_verify_split(_fold_splits_dir / 'test_idx.npy',  _fold_test_idx)
        _save_or_verify_split(_fold_splits_dir / f'labelled_train_idx_f{_f_str}.npy',
                              _split['labelled_train_idx'])
        _save_or_verify_split(_fold_splits_dir / f'unlabelled_train_idx_f{_f_str}.npy',
                              _split['unlabelled_train_idx'])

        print(f"\n{'='*70}")
        print(f"DATA LOADED — fold {_fi + 1}/{CV_N_FOLDS}")
        print(f"{'='*70}")
        print(f"Train: {len(_split['train_loader'])} batches x {BATCH_SIZE}")
        print(f"Test:  {len(_split['test_loader'])} batches x {BATCH_SIZE}")
        print(f"{'='*70}\n")

        _x1, _, _, _is_lab, _ = next(iter(_split['train_loader']))
        print(f"Test batch: {_x1.shape}")
        print(f"  Labelled fraction: {_is_lab.float().mean():.2f}")

        _model_fold, _hist_fold, _bvl_fold, _bep_fold = train_fold(
            _split['train_loader'], _split['test_loader'],
            extract_loader=_split['pca_fit_loader'],
            byol_dir=_fold_byol_dir,
        )

        print(f"\nEvaluating on TEST set (fold {_fi + 1})...")
        _avg_test_loss_fold = evaluate_test(_model_fold, _split['test_loader'])
        print(f"Test Loss: {_avg_test_loss_fold:.4f}  Best Val: {_bvl_fold:.4f}")

        _items.append({
            'fold_idx':             _fi,
            'model':                _model_fold,
            'history':              _hist_fold,
            'best_val_loss':        _bvl_fold,
            'best_epoch':           _bep_fold,
            'avg_test_loss':        _avg_test_loss_fold,
            'train_extract_loader': _split['train_extract_loader'],
            'train_labels':         _split['train_labels'],
            'train_idx':            _split['train_idx'],
            'train_images':         _split['train_images'],
            # fold-specific output dirs (CV only):
            'output_dir':           _fold_out_dir,
            'figures_dir':          _fold_figures_dir,
            'umap_dir':             _fold_umap_dir,
            'byol_dir':             _fold_byol_dir,
            'umap_data_dir':        _fold_umap_data_dir,
            'splits_dir':           _fold_splits_dir,
            # fold-specific data overrides consumed by the downstream loop:
            'test_images':          _split['test_images'],
            'test_labels':          _split['test_labels'],
            'test_idx':             _split['test_idx'],
            'labelled_images':      _split['labelled_images'],
            'unlabelled_images':    _split['unlabelled_images'],
            'unlabelled_train_idx': _split['unlabelled_train_idx'],
            'pretrain_pool_index':  _split['pretrain_pool_index'],
            'pool_exclude_resolved_paths': _fold_pool_exclude_paths,
            'unlab_extract_loader': _split['unlab_extract_loader'],
        })

    # =============================================================================
    # DOWNSTREAM: per-model loop
    # =============================================================================

for _item in _items:
    _fi      = _item['fold_idx']
    _label   = "" if _fi is None else f" (cross_val_{_fi})"
    model                = _item['model']
    history              = _item['history']
    best_val_loss        = _item['best_val_loss']
    best_epoch           = _item['best_epoch']
    avg_test_loss        = _item['avg_test_loss']
    train_extract_loader = _item['train_extract_loader']
    train_labels         = _item['train_labels']
    train_idx            = _item['train_idx']
    train_images         = _item['train_images']

    # Per-fold output dirs (CV) fall back to module-level globals (non-CV)
    _out_dir        = _item.get('output_dir',    OUTPUT_DIR)
    _fig_dir        = _item.get('figures_dir',   FIGURES_DIR)
    _umap_dir_item  = _item.get('umap_dir',      UMAP_DIR)
    _byol_dir_item  = _item.get('byol_dir',      BYOL_DIR)
    _umap_data_dir_item = _item.get('umap_data_dir', UMAP_DATA_DIR)
    _splits_dir_item = _item.get('splits_dir',   SPLITS_DIR)

    # Per-fold data (always present in both CV and non-CV _items dicts)
    _test_images_cur          = _item['test_images']
    _test_labels_cur          = _item['test_labels']
    _test_idx_cur             = _item['test_idx']
    _labelled_images_cur      = _item['labelled_images']
    _unlabelled_images_cur    = _item['unlabelled_images']
    _unlabelled_train_idx_cur = _item['unlabelled_train_idx']
    _pretrain_pool_index_cur  = _item['pretrain_pool_index']
    _pool_exclude_paths_cur   = _item['pool_exclude_resolved_paths']
    _unlab_extract_loader_cur = _item['unlab_extract_loader']

    history['test_loss'] = avg_test_loss

    # New file, independent of the existing *_index.npy files extract_cv_projections.py
    # writes later -- the exact dataset-level indices this fold's BYOL pretraining pool
    # was built from (see suplat.data.pretraining_pool.pretraining_pool_indices).
    np.save(_byol_dir_item / 'pretrain_pool_index.npy', _pretrain_pool_index_cur)

    # =========================================================================
    # SAVE MODEL AND HISTORY
    # =========================================================================
    _chk_path = _out_dir / 'byol_model_best.pt'

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': None,
        'epoch': NUM_EPOCHS,
        'best_val_loss': best_val_loss,
        'test_loss': avg_test_loss,
        'history': history,
        'config': {
            'model_type': MODEL_TYPE,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_epochs': NUM_EPOCHS,
            'warmup_epochs': WARMUP_EPOCHS,
            'grad_clip': GRAD_CLIP,
            'ema_decay': EMA_DECAY,
            'projection_dim': PROJECTION_DIM,
            'hidden_dim': HIDDEN_DIM,
            'encoder_dim': {"efficientnet-b0": 1280, "resnet18": 512, "resnet50": 2048, "convnext-tiny": 768}.get(MODEL_TYPE, 512),
            'weighting': args.weighting,
            'f_label': F_LABEL,
            'data_seed': DATA_SEED,
            'supervision_weight': SUPERVISION_WEIGHT,
            'supervision_weight_schedule': SUPERVISION_WEIGHT_SCHEDULE,
            'projector': PROJECTOR,
            'vicreg_var_weight': VICREG_VAR_WEIGHT,
            'vicreg_cov_weight': VICREG_COV_WEIGHT,
            'vicreg_gamma': VICREG_GAMMA,
            'class_weight_mode': CLASS_WEIGHT_MODE,
            'class_weight_strength': CLASS_WEIGHT_STRENGTH,
            'label_type': args.label_type,
            'inductive': INDUCTIVE,
            'pool_exclude_files': _pool_exclude_paths_cur,
            'pretrain_pool_size': int(len(_pretrain_pool_index_cur)),
        }
    }, _chk_path)

    print(f"Model checkpoint saved to {_chk_path}")

    np.save(_byol_dir_item / 'training_history.npy', history)
    print(f"Training history saved to {_byol_dir_item / 'training_history.npy'}")

    if not args.no_plot_history:
        print(f"\nGenerating training curve plots{_label}...")
        plot_training_curves(history, best_val_loss, best_epoch, MODEL_TYPE, _fig_dir,
                             suffix="", loss_mode="both")

    # =========================================================================
    # PRECISE-BN RECALIBRATION (default on -- see --no-precise-bn help and
    # scripts/recalibrate_bn.py's module docstring). Mutates `model` IN PLACE
    # (BatchNorm running stats only, no weight change) so every extraction
    # call below reads from the recalibrated model -- data/byol/'s saved
    # embeddings are therefore already precise-BN-recalibrated by default,
    # with no separate data/byol_preciseBN/ subdir needed for NEW runs (that
    # subdir convention is only for retroactively recalibrating OLD
    # checkpoints that predate this flag -- see
    # jobs/byol_hyperparameter_tuning/sbatch_recalibrate_bn_nested_v1.sh).
    # byol_model_best.pt above is the AS-TRAINED checkpoint, saved BEFORE
    # this step and left untouched, so it still reflects the exact weights
    # training produced; the recalibrated copy is a new sibling file.
    # =========================================================================
    _test_extract_loader = _make_dataset_loader(_test_images_cur, _test_labels_cur, shuffle=False, drop_last=False)[1]

    if not args.no_precise_bn:
        print(f"\nRunning precise-BN recalibration{_label}...")
        touched_enc = reset_and_enable_cumulative_bn(model.online_encoder)
        touched_proj = reset_and_enable_cumulative_bn(model.online_projector)
        print(f"  Reset {len(touched_enc)} BatchNorm module(s) in the online encoder and "
              f"{len(touched_proj)} in the online projector to cumulative-average mode.")

        if INDUCTIVE:
            # pool_idx (not the train/unlabelled/test loader tuple below) is
            # the pretraining pool's own source of truth once --pool-exclude-
            # file can carve val/earlystop images back out of train/unlab --
            # train_extract_loader/_unlab_extract_loader_cur always cover the
            # WHOLE --f-label pool, unfiltered (see the comment above the
            # --pool-exclude-name block in _build_split_datasets_and_loaders).
            _pool_recal_ds = UnlabelledBYOLDataset(images[_pretrain_pool_index_cur], transform=None)
            _recal_loaders = (DataLoader(_pool_recal_ds, batch_size=BATCH_SIZE, shuffle=False,
                                         num_workers=_nw, pin_memory=use_cuda),)
            _recal_pool_desc = f"pretrain_pool_index ({len(_pretrain_pool_index_cur)} images)"
        else:
            _recal_loaders = (train_extract_loader, _unlab_extract_loader_cur, _test_extract_loader)
            _recal_pool_desc = "train + unlabelled + test pools"
        print(f"  Recalibration pool: {_recal_pool_desc} "
              f"(test {'EXCLUDED (--inductive)' if INDUCTIVE else 'included'}).")

        model.train()
        n_seen = 0
        with torch.no_grad():
            for loader in _recal_loaders:
                for x1, *_rest in loader:
                    x1 = x1.to(device)
                    representation = model.online_encoder(x1)
                    model.online_projector(representation)
                    n_seen += x1.shape[0]
        model.eval()
        print(f"  Recalibration forward pass complete ({n_seen} images: "
              f"{_recal_pool_desc}, unaugmented).")

        _precise_chk_path = _out_dir / 'byol_model_best_preciseBN.pt'
        _precise_ckpt = torch.load(_chk_path, map_location="cpu")
        _precise_ckpt['model_state_dict'] = model.state_dict()
        _precise_ckpt['preciseBN_recalibrated_from'] = str(_chk_path)
        _precise_ckpt['preciseBN_pool_size'] = int(n_seen)
        torch.save(_precise_ckpt, _precise_chk_path)
        print(f"  Recalibrated checkpoint saved to {_precise_chk_path}")

    # =========================================================================
    # EXTRACT PROJECTIONS
    # =========================================================================

    print(f"\nExtracting projections{_label}...")
    train_projections = extract_embeddings_from_loader(
        model, train_extract_loader, MODEL_TYPE, device, max_batches=None
    )
    print(f"   Train set projections: {train_projections.shape}")
    test_projections = extract_embeddings_from_loader(
        model, _test_extract_loader, MODEL_TYPE, device, max_batches=None
    )
    print(f"   Test set projections: {test_projections.shape}")

    np.save(_byol_dir_item / 'labelled_train_projections.npy', train_projections)
    np.save(_byol_dir_item / 'test_projections.npy', test_projections)
    np.save(_splits_dir_item / f'labelled_train_labels_f{_f_str}.npy', train_labels[:len(train_projections)])
    np.save(_splits_dir_item / f'test_labels.npy', _test_labels_cur[:len(test_projections)])

    if len(_unlabelled_images_cur) > 0:
        unlab_projections = extract_embeddings_from_loader(
            model, _unlab_extract_loader_cur, MODEL_TYPE, device, max_batches=None
        )
        print(f"   Unlabelled train set projections: {unlab_projections.shape}")
        np.save(_byol_dir_item / 'unlabelled_train_projections.npy', unlab_projections)
        np.save(_splits_dir_item / f'unlabelled_train_labels_f{_f_str}.npy',
                labels[_unlabelled_train_idx_cur])
    else:
        unlab_projections = None

    print(f"\nProjections saved to {_byol_dir_item}/")

    # =========================================================================
    # [COLLAPSE CHECK] eval-mode standardized RankMe on the SAVED projections
    # -- extends the per-epoch effective_rank in history['effective_rank']
    # above, which is computed on a LIVE TRAINING BATCH (train()-mode forward
    # pass, using that batch's OWN live BatchNorm statistics) and so never
    # notices eval-mode BatchNorm running-stat drift (see
    # scripts/recalibrate_bn.py's module docstring -- the 2026-12-07 collapse
    # diagnosis). This check instead runs on the ACTUAL saved eval-mode
    # arrays, which is what every downstream classifier reads. "Standardized"
    # = RankMe on the per-dimension z-scored array, not the raw one -- raw
    # RankMe is dominated by a few huge-scale dimensions and can mask real
    # collapse (confirmed on the encoder's 1280-dim space during that
    # diagnosis).
    # =========================================================================
    def _standardized_rank(arr):
        std = arr.std(axis=0, keepdims=True)
        std[std < 1e-12] = 1.0
        z = (arr - arr.mean(axis=0, keepdims=True)) / std
        return float(effective_rank(torch.from_numpy(z.astype(np.float32))))

    _collapse_check_train_rank = _standardized_rank(train_projections)
    _collapse_check_test_rank = _standardized_rank(test_projections)
    print(f"[COLLAPSE CHECK] eval-mode standardized RankMe (saved projections){_label}: "
          f"train={_collapse_check_train_rank:.2f}  test={_collapse_check_test_rank:.2f}")
    if _collapse_check_train_rank < 10 or _collapse_check_test_rank < 10:
        print(f"[COLLAPSE CHECK] WARNING: standardized RankMe < 10 in the saved "
              f"eval-mode projections{_label} -- possible representational collapse "
              "(the per-epoch, live-train-mode-batch RankMe above would NOT catch "
              "this). If --no-precise-bn was passed, try without it; otherwise see "
              "scripts/recalibrate_bn.py.")
    history['collapse_check_proj_rank_train'] = _collapse_check_train_rank
    history['collapse_check_proj_rank_test'] = _collapse_check_test_rank
    np.save(_byol_dir_item / 'training_history.npy', history)

    # =========================================================================
    # EXTRACT ENCODINGS (encoder output, before projector)
    # =========================================================================
    print(f"\nExtracting encodings{_label}...")
    train_encodings = extract_raw_embeddings_from_loader(
        model, train_extract_loader, device, max_batches=None
    )
    print(f"   Train set encodings: {train_encodings.shape}")
    test_encodings = extract_raw_embeddings_from_loader(
        model, _test_extract_loader, device, max_batches=None
    )
    print(f"   Test set encodings: {test_encodings.shape}")

    assert len(train_encodings) == len(train_projections), \
        f"Encoding/projection count mismatch (train): {len(train_encodings)} vs {len(train_projections)}"
    assert len(test_encodings) == len(test_projections), \
        f"Encoding/projection count mismatch (test): {len(test_encodings)} vs {len(test_projections)}"
    np.save(_byol_dir_item / 'labelled_train_encodings.npy', train_encodings)
    np.save(_byol_dir_item / 'test_encodings.npy', test_encodings)

    if unlab_projections is not None:
        unlab_encodings = extract_raw_embeddings_from_loader(
            model, _unlab_extract_loader_cur, device, max_batches=None
        )
        print(f"   Unlabelled train set encodings: {unlab_encodings.shape}")
        np.save(_byol_dir_item / 'unlabelled_train_encodings.npy', unlab_encodings)
    else:
        unlab_encodings = None

    print(f"Encodings saved to {_byol_dir_item}/")

    # =========================================================================
    # PCA VARIANCE ANALYSIS  (dimensionality collapse diagnostic)
    # =========================================================================
    print(f"\nComputing PCA variance analysis{_label}...")
    if INDUCTIVE:
        # Fit on pool_idx projections only -- train_projections/unlab_projections
        # cover the WHOLE --f-label pool, unfiltered, so --pool-exclude-name
        # images must be mapped out via pool_idx, not just test (already
        # absent from train_projections/unlab_projections/test_projections
        # entirely -- there is no test block to drop here).
        _idx_order = train_idx if unlab_projections is None \
            else np.concatenate([train_idx, _unlabelled_train_idx_cur])
        _proj_order = train_projections if unlab_projections is None \
            else np.concatenate([train_projections, unlab_projections])
        _row_of_idx = {int(i): r for r, i in enumerate(_idx_order)}
        _pool_rows = np.array([_row_of_idx[int(i)] for i in _pretrain_pool_index_cur], dtype=np.int64)
        _pca_all = _proj_order[_pool_rows]
    else:
        _pca_sources = [unlab_projections, train_projections, test_projections]
        _pca_all = np.concatenate([p for p in _pca_sources if p is not None])
    _n_pca_components = min(128, _pca_all.shape[1])
    _pca_diag = PCA(n_components=_n_pca_components, random_state=TRAINING_SEED)
    _pca_diag.fit(_pca_all)

    _cumvar   = np.cumsum(_pca_diag.explained_variance_ratio_)
    _n_95     = int(np.searchsorted(_cumvar, 0.95)) + 1 if _cumvar[-1] >= 0.95 else f">{_n_pca_components}"
    _n_99     = int(np.searchsorted(_cumvar, 0.99)) + 1 if _cumvar[-1] >= 0.99 else f">{_n_pca_components}"
    print(f"  Projection dim : {_pca_all.shape[1]}d  ({len(_pca_all)} sources)")
    print(f"  Dims for 95%% variance : {_n_95}")
    print(f"  Dims for 99%% variance : {_n_99}")
    print(f"  Variance in first {_n_pca_components} components : {_cumvar[-1]:.4f}")

    fig, ax = plt.subplots(figsize=(max(6, _n_pca_components * 0.25), 4))
    ax.bar(np.arange(1, _n_pca_components + 1),
           _pca_diag.explained_variance_ratio_ * 100,
           color="tab:blue", width=1.0)
    if isinstance(_n_95, int):
        ax.axvline(_n_95, color="tab:orange", linestyle="--", linewidth=1.5,
                   label=f"95% variance ({_n_95}d)")
    if isinstance(_n_99, int):
        ax.axvline(_n_99, color="tab:red", linestyle=":", linewidth=1.5,
                   label=f"99% variance ({_n_99}d)")
    ax.set_xlabel("PCA component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title(
        f"Latent space PCA variance  —  {_pca_all.shape[1]}d projection\n"
        f"95% in {_n_95}d  |  99% in {_n_99}d  |  {_n_pca_components}-component coverage: {_cumvar[-1]:.3f}"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    _pca_fig_path = _fig_dir / "pca_variance.png"
    fig.savefig(_pca_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  PCA variance plot saved to {_pca_fig_path}")

    # =========================================================================
    # UMAP VISUALIZATIONS
    # =========================================================================
    if not args.no_plot_umap:
        print(f"\nGenerating UMAP visualizations{_label}...")

        CLASS_NAMES = {
            'initial':     ['FRI', 'FRII', 'Hybrids', 'Spirals', 'Relaxed doubles'],
            'morphology':  ['C-curvature', 'S-curvature', 'Misalignment', 'Wings', 'X-shaped',
                            'Straight jets', 'Multiple hotspots', 'Continuous jets', 'Banding',
                            'One-sided', 'Restarted'],
            'environment': ['Cluster', 'Merger', 'Diffuse emission', 'Unknown'],
            'derived':     ['Compact+hybrids', 'Hybrid FRI/FRII', 'Curved FRIs',
                            'Curved FRIIs', 'Straight+multi hotspots'],
        }

        _enc_parquet  = _umap_data_dir_item / 'umap_encodings.parquet'
        _proj_parquet = _umap_data_dir_item / 'umap_projections.parquet'

        if _enc_parquet.exists() and _proj_parquet.exists():
            # ── Load coordinates and metadata from cached parquets ─────────────
            print("  Loading UMAP coordinates from cached parquet files...")
            _enc_df  = pd.read_parquet(_enc_parquet)
            _proj_df = pd.read_parquet(_proj_parquet)

            _all_2d        = _enc_df[['umap_x', 'umap_y']].values
            _proj_2d       = _proj_df[['umap_x', 'umap_y']].values
            _all_lf        = _enc_df[LABEL_COLS].values.astype(np.int64)
            _all_pixel_sum = _enc_df['pixel_sum'].values
            _interest      = _enc_df['interest_score'].values.astype(float)

            _split_col = _enc_df['split'].values
            _n_ul = int((_split_col == 'unlabelled_train').sum())
            _n_tr = int((_split_col == 'labelled_train').sum())
            _n_te = int((_split_col == 'test').sum())
            _mask_ul = _split_col == 'unlabelled_train'
            _mask_tr = _split_col == 'labelled_train'
            _mask_te = _split_col == 'test'
        else:
            # ── Fit UMAP and save parquets ─────────────────────────────────────
            _n_tr = len(train_projections)
            _n_te = len(test_projections)

            _lf_train = labels_full[train_idx][:_n_tr]
            _lf_test  = labels_full[_test_idx_cur][:_n_te]

            if unlab_encodings is not None:
                _n_ul = len(unlab_encodings)
                _lf_unlab = np.zeros((_n_ul, _lf_train.shape[1]), dtype=_lf_train.dtype)
                _parts = [unlab_encodings, train_encodings]
                _lf_parts = [_lf_unlab, _lf_train]
            else:
                _n_ul = 0
                _parts = [train_encodings]
                _lf_parts = [_lf_train]
            _parts.append(test_encodings)
            _lf_parts.append(_lf_test)
            _all_proj = np.concatenate(_parts)
            _all_lf   = np.concatenate(_lf_parts)

            _n_all = _n_ul + _n_tr + _n_te
            _mask_ul = np.zeros(_n_all, dtype=bool); _mask_ul[:_n_ul] = True
            _mask_tr = np.zeros(_n_all, dtype=bool); _mask_tr[_n_ul:_n_ul+_n_tr] = True
            _mask_te = np.zeros(_n_all, dtype=bool); _mask_te[_n_ul+_n_tr:] = True

            _, _all_2d = fit_umap(_all_proj, args.umap_n_neighbors, args.umap_min_dist, TRAINING_SEED)

            _proj_parts = ([unlab_projections] if unlab_encodings is not None else []) + [train_projections, test_projections]
            _all_projections = np.concatenate(_proj_parts)
            _, _proj_2d = fit_umap(_all_projections, args.umap_n_neighbors, args.umap_min_dist, TRAINING_SEED)

            _img_parts = []
            if unlab_encodings is not None:
                _img_parts.append(_unlabelled_images_cur[:_n_ul])
            _img_parts.append(train_images[:_n_tr])
            _img_parts.append(_test_images_cur[:_n_te])
            _all_images_arr = np.concatenate(_img_parts, axis=0)
            _all_pixel_sum = _all_images_arr.sum(axis=(1, 2))

            _lf_b = _all_lf.astype(bool)
            _interest = np.ones(len(_all_lf), dtype=float)
            for _score, _cols in reversed(TIERS):
                _col_idx = [LABEL_COLS.index(c) for c in _cols]
                _interest[_lf_b[:, _col_idx].any(axis=1)] = _score

            _split_col = np.array(
                (['unlabelled_train'] * _n_ul if _n_ul > 0 else []) +
                ['labelled_train'] * _n_tr +
                ['test'] * _n_te
            )
            _lf_true = np.concatenate(
                ([labels_full[_unlabelled_train_idx_cur][:_n_ul]] if _n_ul > 0 else []) +
                [_lf_train, _lf_test]
            )
            _umap_meta = pd.DataFrame({'split': _split_col})
            for _ci, _cn in enumerate(LABEL_COLS):
                _umap_meta[_cn] = _lf_true[:, _ci].astype(int)
            _umap_meta['pixel_sum'] = _all_pixel_sum
            _umap_meta['interest_score'] = _interest.astype(int)

            _enc_df = _umap_meta.copy()
            _enc_df['umap_x'] = _all_2d[:, 0]
            _enc_df['umap_y'] = _all_2d[:, 1]
            _enc_df.to_parquet(_enc_parquet, index=False)

            _proj_df = _umap_meta.copy()
            _proj_df['umap_x'] = _proj_2d[:, 0]
            _proj_df['umap_y'] = _proj_2d[:, 1]
            _proj_df.to_parquet(_proj_parquet, index=False)
            print(f"  UMAP metadata saved to {_umap_data_dir_item}/")

        # ── Produce all figures from whichever source ──────────────────────────
        _split_masks_all = {}
        if _n_ul > 0:
            _split_masks_all['Unlabelled train'] = _mask_ul
        _tr_key = 'Labelled train' if len(_labelled_images_cur) > 0 else 'Unlabelled train'
        _split_masks_all[_tr_key] = _mask_tr
        _split_masks_all['Test'] = _mask_te

        for _space, _2d, _prefix in [('Encodings', _all_2d, 'enc'), ('Projections', _proj_2d, 'proj')]:
            for _col in ('initial', 'morphology', 'train_labelled'):
                plot_umap_single(
                    _2d, _all_lf, _col, CLASS_NAMES, LABEL_RANGES,
                    title=f'{_space} — {_col}',
                    save_path=_umap_dir_item / f'{_prefix}_all_{_col}.png',
                    split_masks=_split_masks_all,
                )

            plot_umap_scalar(
                _2d, _all_pixel_sum,
                title=f'{_space} — brightness',
                cbar_label='Total pixel sum',
                save_path=_umap_dir_item / f'{_prefix}_all_brightness.png',
                cmap='plasma',
            )

            plot_umap_scalar(
                _2d, _interest,
                title=f'{_space} — interest score',
                cbar_label='Interest score',
                save_path=_umap_dir_item / f'{_prefix}_all_interest.png',
                cmap='plasma',
                vmin=1, vmax=4,
                cbar_ticks=[1, 2, 3, 4],
            )

            plot_umap_outliers(
                _2d[:_n_tr],
                train_images[:_n_tr],
                OUTPUT_DIR=_umap_dir_item,
                labels=train_labels[:_n_tr],
                save_prefix=f"{_prefix}_outliers",
            )

        print(f"\nUMAP plots saved to {_umap_dir_item}/")

    # =========================================================================
    # CLUSTERING METRICS
    # =========================================================================
    if not args.no_metrics:
        metrics = {}
        _metric_splits = [('train', train_projections, train_labels[:len(train_projections)]),
                          ('test', test_projections, _test_labels_cur[:len(test_projections)])]
        _all_m_projs  = []
        _all_m_labels = []
        if unlab_projections is not None:
            _all_m_projs.append(unlab_projections)
            _all_m_labels.append(np.zeros((len(unlab_projections), train_labels.shape[1]),
                                          dtype=train_labels.dtype))
        _all_m_projs.append(train_projections)
        _all_m_labels.append(train_labels[:len(train_projections)])
        _all_m_projs.append(test_projections)
        _all_m_labels.append(_test_labels_cur[:len(test_projections)])
        _metric_splits.append(('all', np.concatenate(_all_m_projs), np.concatenate(_all_m_labels)))
        for split, projections, split_labels in _metric_splits:
            metrics[split] = {'fri_vs_frii': {}, 'base_classes': {}}
            fri_only = (split_labels[:, 0] == 1) & (split_labels[:, 1] == 0)
            frii_only = (split_labels[:, 1] == 1) & (split_labels[:, 0] == 0)
            combined_fri_frii = fri_only | frii_only
            labels_hot = np.argmax(split_labels[combined_fri_frii][:, :2], axis=1)
            metrics[split]['fri_vs_frii'] = {
                'silhouette': float(silhouette_score(projections[combined_fri_frii], labels_hot)),
                'davies_bouldin': float(davies_bouldin_score(projections[combined_fri_frii], labels_hot)),
                'calinski_harabasz': float(calinski_harabasz_score(projections[combined_fri_frii], labels_hot))
            }
            fri_only = (split_labels[:, 0] == 1) & (split_labels[:, :5].sum(axis=1) == 1)
            frii_only = (split_labels[:, 1] == 1) & (split_labels[:, :5].sum(axis=1) == 1)
            all_hybrids = (split_labels[:, 2] == 1)
            spirals_only = (split_labels[:, 3] == 1) & (split_labels[:, :5].sum(axis=1) == 1)
            relaxed_doubles_only = (split_labels[:, 4] == 1) & (split_labels[:, :5].sum(axis=1) == 1)
            combined = fri_only | frii_only | all_hybrids | spirals_only | relaxed_doubles_only

            labels_hot = np.argmax(split_labels[combined][:, :5], axis=1)
            labels_hot[all_hybrids[combined]] = 2
            metrics[split]['base_classes'] = {
                'silhouette': float(silhouette_score(projections[combined], labels_hot)),
                'davies_bouldin': float(davies_bouldin_score(projections[combined], labels_hot)),
                'calinski_harabasz': float(calinski_harabasz_score(projections[combined], labels_hot))
            }

        with open(_out_dir / 'projection_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Projection clustering metrics saved to {_out_dir / 'projection_metrics.json'}")

if CROSS_VAL and args.fold is None:
    # Skipped entirely when --fold restricts this run to one fold: _items
    # would only hold that one fold, so a "mean/std across 5 folds"
    # cv_summary.json here would be both misleading (n_folds says 5) and
    # unsafe to write (a sibling invocation for a DIFFERENT fold under the
    # same run_name could race to overwrite the same file -- see the
    # --fold completion-marker note above).
    _cv_losses = [_it['avg_test_loss'] for _it in _items]
    _cv_summary = {
        'n_folds': CV_N_FOLDS,
        'fold_test_losses': _cv_losses,
        'mean_test_loss': float(np.mean(_cv_losses)),
        'std_test_loss':  float(np.std(_cv_losses)),
    }
    with open(OUTPUT_DIR / 'cv_summary.json', 'w') as _fh:
        json.dump(_cv_summary, _fh, indent=4)
    print(f"\nCV summary ({CV_N_FOLDS} folds): "
          f"mean_test_loss={_cv_summary['mean_test_loss']:.4f} "
          f"± {_cv_summary['std_test_loss']:.4f}")
    print(f"  Per-fold: {[f'{v:.4f}' for v in _cv_losses]}")

print(f"\n{'='*70}")
print("SCRIPT COMPLETE")
print(f"{'='*70}")
print(f"All outputs saved to: {OUTPUT_DIR.absolute()}")
print(f"{'='*70}\n")

# Signal successful completion for downstream scripts
with open(OUTPUT_DIR / 'status.json', 'w') as _fh:
    json.dump({'status': 'complete',
               'finished_at': datetime.now().isoformat()}, _fh)
