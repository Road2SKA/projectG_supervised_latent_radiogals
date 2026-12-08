"""
sanity_check_paired_stats.py — reproduces two Fig. B.1 / Appendix B numbers
("MLP (w_sup=0.1) vs w_sup=0" and "MLP (w_sup=0.1) vs Supervised", Macro F1
P(Delta>0)) using suplat.eval.paired_stats.paired_comparison() on the exact
per-fold test_probs.npy/test_labels.npy files notebooks/classification.ipynb
itself reads for those two comparisons (see its "s54codecell01" cell:
_s54_load_fold_probsets() for "MLP"/"Supervised", _corrected_resampled_ttest()
+ _add_comparison() for the stats). This is a standalone read of those same
files -- it does not import or execute the notebook.

CPU only. No training, no GPU.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.eval.paired_stats import paired_comparison

PROJECT = Path(__file__).resolve().parent.parent
N_FOLDS = 5

MLP_SW01_DIR = PROJECT / "outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.1_f1/data_seed_2/training_seed_2"
MLP_SW00_DIR = PROJECT / "outputs/byol_runs/pd128_qext_v1_wd1e-3_lrconst_sw0.0_f1/data_seed_2/training_seed_2"
SUP_DIR = PROJECT / "outputs/_archive/classifiers/supervised_noes_cv5/without_generative"

# n_train/n_test (mean over the 5 data_seed=2 CV folds), same files/convention
# as notebooks/classification.ipynb's "_s54_n_train"/"_s54_n_test" cell.
SPLITS_ROOT = PROJECT / "outputs/data_splits/2"


def macro_f1_per_fold(probs_path, labels_path):
    probs = np.load(probs_path)
    labels = np.load(labels_path)
    y_true = labels.argmax(axis=1) if labels.ndim == 2 else labels
    y_pred = probs.argmax(axis=1)
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def mlp_f1_per_fold(byol_run_dir):
    return [
        macro_f1_per_fold(
            byol_run_dir / f"cross_val_{k}/data/downstream_classifiers/initial_pure_cwNone"
                          / "mlp_v2_256_wd1e-3_es02_projections_test_probs.npy",
            byol_run_dir / f"cross_val_{k}/data/downstream_classifiers/initial_pure_cwNone"
                          / "projections_test_labels.npy",
        )
        for k in range(N_FOLDS)
    ]


def supervised_f1_per_fold():
    return [
        macro_f1_per_fold(
            SUP_DIR / f"retrain_sup_noes_cv5_ep20_fold{k}/test_probs.npy",
            SUP_DIR / f"retrain_sup_noes_cv5_ep20_fold{k}/test_labels.npy",
        )
        for k in range(N_FOLDS)
    ]


def main():
    n_train, n_test = [], []
    for k in range(N_FOLDS):
        split_dir = SPLITS_ROOT / f"cross_val_{k}"
        n_train.append(len(np.load(split_dir / "train_idx.npy")))
        n_test.append(len(np.load(split_dir / "test_idx.npy")))
    n_train_mean, n_test_mean = float(np.mean(n_train)), float(np.mean(n_test))
    print(f"n_train (mean over folds) = {n_train_mean:.1f}   "
          f"n_test (mean over folds) = {n_test_mean:.1f}")

    mlp_sw01 = mlp_f1_per_fold(MLP_SW01_DIR)
    mlp_sw00 = mlp_f1_per_fold(MLP_SW00_DIR)
    sup = supervised_f1_per_fold()
    print(f"\nMLP macro F1 per fold  (sw=0.1): {[f'{v:.4f}' for v in mlp_sw01]}")
    print(f"MLP macro F1 per fold  (sw=0.0): {[f'{v:.4f}' for v in mlp_sw00]}")
    print(f"Supervised macro F1 per fold:    {[f'{v:.4f}' for v in sup]}")

    diffs_vs_sw0 = np.array(mlp_sw01) - np.array(mlp_sw00)
    diffs_vs_sup = np.array(mlp_sw01) - np.array(sup)

    row_vs_sw0 = paired_comparison(
        diffs_vs_sw0, n_train_mean, n_test_mean,
        comparison="MLP: w_sup=0.1 vs w_sup=0", metric="Macro F1")
    row_vs_sup = paired_comparison(
        diffs_vs_sup, n_train_mean, n_test_mean,
        comparison="MLP (w_sup=0.1) vs Supervised", metric="Macro F1")

    print(f"\n{row_vs_sw0['comparison']} [{row_vs_sw0['metric']}]: "
          f"mean_diff={row_vs_sw0['mean_diff']:.4f}  "
          f"CI=[{row_vs_sw0['ci_lo']:.4f}, {row_vs_sw0['ci_hi']:.4f}]  "
          f"n_pos={row_vs_sw0['n_pos']}/5  "
          f"P(Delta>0)={row_vs_sw0['p_pos']:.4f}  "
          f"p_corrected={row_vs_sw0['p']:.4f}  p_uncorrected={row_vs_sw0['p_uncorrected']:.4f}")
    print(f"{row_vs_sup['comparison']} [{row_vs_sup['metric']}]: "
          f"mean_diff={row_vs_sup['mean_diff']:.4f}  "
          f"CI=[{row_vs_sup['ci_lo']:.4f}, {row_vs_sup['ci_hi']:.4f}]  "
          f"n_pos={row_vs_sup['n_pos']}/5  "
          f"P(Delta>0)={row_vs_sup['p_pos']:.4f}  "
          f"p_corrected={row_vs_sup['p']:.4f}  p_uncorrected={row_vs_sup['p_uncorrected']:.4f}")

    print(f"\nExpected (Fig. B.1 / Appendix B): MLP macro P(Delta>0) = 0.98 and 0.96")


if __name__ == "__main__":
    main()
