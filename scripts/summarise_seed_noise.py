"""
summarise_seed_noise.py -- seed-variance (run-to-run noise) estimate for the
fold-0 transductive-vs-inductive w_sup comparison
(outputs/logs/inductive/06_comparison.md).

Reads 3 training-seed replicates per pipeline (default --seeds 2 3 4):
  - replicate training_seed_2 is the ALREADY-EXISTING fold-0 result, read
    straight from outputs/final_classifiers/ (transductive) /
    outputs/inductive/final_classifiers/ (inductive) -- never re-run here.
  - replicates training_seed_3/4 are produced by
    jobs/seed_noise/submit_seed_noise_fold0.sh under
    outputs/seed_noise/<pipeline>/final_classifiers/, one extra
    training_seed_<N>/ directory level under each cell's cross_val_0/ (see
    jobs/sbatch_prod_heads_nested_seed2_v1_pbn.sh's SEED_NOISE_ROOT-gated
    SEED_SUBDIR).

For each of the 10 (classifier, input) groups x 2 w_sup values x 2
pipelines: reads test_metrics.json's test_macro_f1 directly, and recomputes
test_pr_auc from test_probs.npy + the shared fold-0 test-set labels (same
one-vs-rest macro average_precision_score definition
scripts/summarise_production_seed2.py's _compute_extra_test_metrics uses) --
replicates 3/4 never have a long.csv built for them (no
summarise_production_seed2.py run against the new seed_noise root), so
every replicate here is read the exact same way, for consistency.

Writes outputs/logs/seed_noise/seed_noise.md: a per-cell Δ (transductive -
inductive, of the 3-replicate means) vs its standard error
sqrt(s_trans^2/n_trans + s_ind^2/n_ind) summary table, followed by the raw
per-replicate values. A missing replicate (job not yet run) is reported as
"n/a" in both tables rather than crashing -- n_trans/n_ind in the summary
table always reflects how many replicates actually had data.

Read-only: never writes anywhere except the single --out markdown file. No
embeddings/checkpoints are touched or regenerated.

Usage:
    python scripts/summarise_seed_noise.py \\
        --repo-root . \\
        --seeds 2 3 4 \\
        --baseline-seed 2 \\
        --out outputs/logs/seed_noise/seed_noise.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from suplat.data.label_sets import filter_dataset_rows, is_pure_label_set  # noqa: E402

TASK = "wsup"
FOLD = "0"
SW_VALUES = ["0.0", "0.1"]
LABEL_SET = "initial_pure"
PIPELINES = ["transductive", "inductive"]
METRICS = ["test_macro_f1", "test_pr_auc"]
METRIC_LABEL = {"test_macro_f1": "macro_f1", "test_pr_auc": "pr_auc"}

# group directory name (as written by sbatch_prod_heads_nested_seed2_v1_pbn.sh /
# sbatch_prod_knn_rf_nested_seed2_v1_pbn.sh's GROUP_TAG) -> (model, input),
# same mapping scripts/compare_inductive_fold0.py's MODELS/INPUTS implies.
GROUPS = [
    ("Linear_encoder", "linear", "encoder"),
    ("Linear_projection", "linear", "projection"),
    ("MLP1_encoder", "mlp256", "encoder"),
    ("MLP1_projection", "mlp256", "projection"),
    ("MLP2_encoder", "mlp512x256", "encoder"),
    ("MLP2_projection", "mlp512x256", "projection"),
    ("KNN_encoder", "knn", "encoder"),
    ("KNN_projection", "knn", "projection"),
    ("RF_encoder", "rf", "encoder"),
    ("RF_projection", "rf", "projection"),
]
INPUTS = ["encoder", "projection"]


def _run_suffix(sw):
    return f"sw{sw}_f1" + ("_labelfix" if sw != "0.0" else "")


def cell_dir(repo_root, seed_noise_root, pipeline, group, sw, seed, baseline_seed):
    """Directory containing this (pipeline, group, sw, seed) cell's
    test_metrics.json / test_probs.npy."""
    run_suffix = _run_suffix(sw)
    if seed == baseline_seed:
        base = repo_root / ("outputs/inductive" if pipeline == "inductive" else "outputs") / "final_classifiers"
        return base / TASK / group / run_suffix / f"cross_val_{FOLD}"
    base = repo_root / seed_noise_root / pipeline / "final_classifiers"
    return base / TASK / group / run_suffix / f"cross_val_{FOLD}" / f"training_seed_{seed}"


def _macro_pr_auc(y_target, probs):
    """Per-class one-vs-rest PR-AUC, averaged over classes where the test
    fold has both outcomes present -- same definition as
    scripts/summarise_production_seed2.py's _macro_binary_metric."""
    n_classes = y_target.shape[1]
    scores = []
    for c in range(n_classes):
        y_col = y_target[:, c]
        if len(np.unique(y_col)) < 2:
            continue
        scores.append(average_precision_score(y_col, probs[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


class TestTargetCache:
    """Lazily loads the shared fold-0 test-set targets y_test (initial_pure,
    same for every cell/replicate/pipeline -- data_seed is fixed at 2 and
    outputs/inductive/data_splits is a symlink to outputs/data_splits, so
    there is exactly one test_idx.npy/labels_filtered.npy pair for all of
    this)."""

    def __init__(self, repo_root, data_dir):
        self._repo_root = repo_root
        self._data_dir = data_dir
        self._y_test = None

    def get(self):
        if self._y_test is None:
            assert is_pure_label_set(LABEL_SET)
            labels_full = np.load(self._data_dir / "labels_filtered.npy")
            test_idx_raw = np.load(
                self._repo_root / "outputs" / "data_splits" / "2" / f"cross_val_{FOLD}" / "test_idx.npy")
            _, y_test = filter_dataset_rows(
                labels_full, test_idx_raw, LABEL_SET, is_pure=True, assert_filtered=False)
            self._y_test = y_test
        return self._y_test


def load_cell(path, y_test, *, warn_context=None):
    """Returns {"test_macro_f1": float, "test_pr_auc": float} or None if
    this cell's output doesn't exist (yet). When warn_context is given (a
    string describing which (pipeline, group, sw, seed) this path is for),
    a missing cell is also reported to stderr with the exact path tried,
    so a lookup miss is diagnosable without re-deriving cell_dir by hand."""
    metrics_path = path / "test_metrics.json"
    probs_path = path / "test_probs.npy"
    if not metrics_path.is_file() or not probs_path.is_file():
        if warn_context is not None:
            print(
                f"[summarise_seed_noise] missing cell ({warn_context}): {path} "
                f"(test_metrics.json={'found' if metrics_path.is_file() else 'MISSING'}, "
                f"test_probs.npy={'found' if probs_path.is_file() else 'MISSING'})",
                file=sys.stderr,
            )
        return None
    with open(metrics_path) as fh:
        metrics = json.load(fh)
    probs = np.load(probs_path)
    n_classes = probs.shape[1]
    y_target = np.eye(n_classes, dtype=np.float32)[y_test]
    return {
        "test_macro_f1": float(metrics["test_macro_f1"]),
        "test_pr_auc": _macro_pr_auc(y_target, probs),
    }


def mean_std(values):
    """(mean, sample_std, n) over the non-None values in `values`. sample_std
    uses ddof=1 (undefined, NaN, for n<2)."""
    clean = [v for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan"), 0
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else float("nan")
    return mean, std, n


def fmt(x, nd=4):
    try:
        if x != x:  # NaN
            return "n/a"
    except TypeError:
        return "n/a"
    if x is None:
        return "n/a"
    return f"{x:.{nd}f}"


def delta_and_se(trans_mean, trans_std, n_trans, ind_mean, ind_std, n_ind):
    if n_trans == 0 or n_ind == 0 or trans_mean != trans_mean or ind_mean != ind_mean:
        return float("nan"), float("nan")
    delta = trans_mean - ind_mean
    if n_trans < 2 or n_ind < 2 or trans_std != trans_std or ind_std != ind_std:
        return delta, float("nan")
    se = float(np.sqrt((trans_std ** 2) / n_trans + (ind_std ** 2) / n_ind))
    return delta, se


def welch_t_and_p(trans_std, n_trans, ind_std, n_ind, delta, se):
    """Welch's t-statistic and two-sided p-value for the difference of
    means, given the already-computed delta/se (delta_and_se's SE is the
    same sqrt(s_trans^2/n_trans + s_ind^2/n_ind) Welch's test uses).
    Degrees of freedom via the Welch-Satterthwaite equation. NaN whenever
    se is undefined (n<2 on either side) or exactly zero (degenerate,
    t undefined)."""
    if se != se or se <= 0:
        return float("nan"), float("nan")
    t_stat = delta / se
    var_trans = trans_std ** 2 / n_trans
    var_ind = ind_std ** 2 / n_ind
    denom = (var_trans ** 2) / (n_trans - 1) + (var_ind ** 2) / (n_ind - 1)
    if denom <= 0:
        return float(t_stat), float("nan")
    df = (var_trans + var_ind) ** 2 / denom
    p_val = float(2 * stats.t.sf(abs(t_stat), df))
    return float(t_stat), p_val


def _validate_seeds(seeds, baseline_seed):
    """--baseline-seed must be one of --seeds -- otherwise the
    already-existing fold-0 replicate is silently excluded from every
    cell, undercounting n_trans/n_ind without any error (the 2026-12-18
    incident: SEEDS=3 4 was forwarded to --seeds for the summarise stage,
    dropping training_seed_2 and reporting n=2 everywhere)."""
    if baseline_seed not in seeds:
        raise ValueError(
            f"--baseline-seed {baseline_seed} not in --seeds {seeds} -- the already-existing "
            "fold-0 replicate would be silently excluded, undercounting n_trans/n_ind for "
            "every cell. Pass --seeds including the baseline seed, e.g. "
            f"--seeds {baseline_seed} {' '.join(str(s) for s in seeds)}.")


def build_report(repo_root, seed_noise_root, data_dir, seeds, baseline_seed):
    _validate_seeds(seeds, baseline_seed)
    cache = TestTargetCache(repo_root, data_dir)
    y_test = cache.get()

    # cells[pipeline][group][sw][seed] -> loaded cell dict or None
    cells = {p: {g: {sw: {} for sw in SW_VALUES} for g, _, _ in GROUPS} for p in PIPELINES}
    for pipeline in PIPELINES:
        for group, _, _ in GROUPS:
            for sw in SW_VALUES:
                for seed in seeds:
                    d = cell_dir(repo_root, seed_noise_root, pipeline, group, sw, seed, baseline_seed)
                    ctx = f"pipeline={pipeline} group={group} sw={sw} seed={seed}"
                    cells[pipeline][group][sw][seed] = load_cell(d, y_test, warn_context=ctx)

    summary_rows = []
    for group, model, input_ in GROUPS:
        for sw in SW_VALUES:
            for metric in METRICS:
                trans_vals = [
                    (cells["transductive"][group][sw][s] or {}).get(metric) for s in seeds]
                ind_vals = [
                    (cells["inductive"][group][sw][s] or {}).get(metric) for s in seeds]
                t_mean, t_std, n_t = mean_std(trans_vals)
                i_mean, i_std, n_i = mean_std(ind_vals)
                delta, se = delta_and_se(t_mean, t_std, n_t, i_mean, i_std, n_i)
                t_stat, p_val = welch_t_and_p(t_std, n_t, i_std, n_i, delta, se)
                summary_rows.append({
                    "model": model, "input": input_, "sw": sw, "metric": METRIC_LABEL[metric],
                    "n_trans": n_t, "n_ind": n_i,
                    "trans_mean": t_mean, "trans_std": t_std,
                    "ind_mean": i_mean, "ind_std": i_std,
                    "delta": delta, "se": se, "t": t_stat, "p": p_val,
                })

    # Backbone-level: mean test_macro_f1 over the 5 classifiers sharing an
    # input (linear, mlp256, mlp512x256, knn, rf), per (pipeline, input, sw,
    # seed) -- a single per-backbone/seed number, independent of which
    # downstream classifier reads the embeddings.
    groups_by_input = {inp: [g for g, _, i in GROUPS if i == inp] for inp in INPUTS}
    backbone_vals = {p: {inp: {sw: {} for sw in SW_VALUES} for inp in INPUTS} for p in PIPELINES}
    for pipeline in PIPELINES:
        for inp in INPUTS:
            for sw in SW_VALUES:
                for seed in seeds:
                    vals = [
                        (cells[pipeline][g][sw][seed] or {}).get("test_macro_f1")
                        for g in groups_by_input[inp]
                    ]
                    vals = [v for v in vals if v is not None]
                    backbone_vals[pipeline][inp][sw][seed] = float(np.mean(vals)) if vals else None

    backbone_summary_rows = []
    for inp in INPUTS:
        for sw in SW_VALUES:
            trans_vals = [backbone_vals["transductive"][inp][sw][s] for s in seeds]
            ind_vals = [backbone_vals["inductive"][inp][sw][s] for s in seeds]
            t_mean, t_std, n_t = mean_std(trans_vals)
            i_mean, i_std, n_i = mean_std(ind_vals)
            delta, se = delta_and_se(t_mean, t_std, n_t, i_mean, i_std, n_i)
            t_stat, p_val = welch_t_and_p(t_std, n_t, i_std, n_i, delta, se)
            backbone_summary_rows.append({
                "input": inp, "sw": sw, "n_trans": n_t, "n_ind": n_i,
                "trans_mean": t_mean, "ind_mean": i_mean, "delta": delta, "se": se, "t": t_stat,
            })

    lines = [
        "# Seed-variance (run-to-run noise) estimate -- fold-0 transductive vs inductive",
        "",
        f"task={TASK}, fold={FOLD}, label_set={LABEL_SET}, sw in {SW_VALUES}, "
        f"seeds={seeds} (replicate training_seed_{baseline_seed} is the "
        "already-existing fold-0 result; the others are the seed-noise "
        "jobs' new training-seed replicates). test_pr_auc is recomputed "
        "here from test_probs.npy for every replicate (not read back from "
        "any long.csv). Δ = transductive − inductive, of the 3-replicate "
        "means; SE = sqrt(s_trans²/n_trans + s_ind²/n_ind); t/p are Welch's "
        "unequal-variance t-test (two-sided, Welch-Satterthwaite df) on that "
        "same Δ/SE. A cell with n_trans or n_ind < 2 has an undefined (n/a) "
        "SE, t, p and sample std.",
        "",
        "## Summary: Δ (transductive − inductive), Welch's t-test",
        "",
        "| classifier | input | sw | metric | n_trans | n_ind | trans_mean | trans_std "
        "| ind_mean | ind_std | Δ | SE | t | p |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['input']} | {r['sw']} | {r['metric']} "
            f"| {r['n_trans']} | {r['n_ind']} "
            f"| {fmt(r['trans_mean'])} | {fmt(r['trans_std'])} "
            f"| {fmt(r['ind_mean'])} | {fmt(r['ind_std'])} "
            f"| {fmt(r['delta'])} | {fmt(r['se'])} | {fmt(r['t'], 2)} | {fmt(r['p'], 4)} |"
        )
    lines.append("")

    lines.append("## Backbone-level: mean macro F1 over the five classifiers")
    lines.append("")
    lines.append(
        "Each cell averages test_macro_f1 over the 5 classifiers sharing that input "
        "(linear, mlp256, mlp512x256, knn, rf) for a given (pipeline, input, sw, seed) -- "
        "one number per backbone/seed, independent of which downstream classifier is used."
    )
    lines.append("")
    lines.append("### Per-seed values")
    lines.append("")
    seed_cols_bb = " | ".join(f"training_seed_{s}" for s in seeds)
    seed_sep_bb = " | ".join("---" for _ in seeds)
    lines.append(f"| arm | input | sw | {seed_cols_bb} |")
    lines.append(f"|---|---|---|{seed_sep_bb}|")
    for pipeline in PIPELINES:
        for inp in INPUTS:
            for sw in SW_VALUES:
                vals = " | ".join(fmt(backbone_vals[pipeline][inp][sw][s]) for s in seeds)
                lines.append(f"| {pipeline} | {inp} | {sw} | {vals} |")
    lines.append("")
    lines.append("### Summary: Δ (transductive − inductive), SE, Welch t")
    lines.append("")
    lines.append("| input | sw | n_trans | n_ind | trans_mean | ind_mean | Δ | SE | t |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in backbone_summary_rows:
        lines.append(
            f"| {r['input']} | {r['sw']} | {r['n_trans']} | {r['n_ind']} "
            f"| {fmt(r['trans_mean'])} | {fmt(r['ind_mean'])} "
            f"| {fmt(r['delta'])} | {fmt(r['se'])} | {fmt(r['t'], 2)} |"
        )
    lines.append("")

    lines.append("## Per-replicate raw values")
    lines.append("")
    seed_cols = " | ".join(f"training_seed_{s}" for s in seeds)
    seed_sep = " | ".join("---" for _ in seeds)
    for group, model, input_ in GROUPS:
        lines.append(f"### {group} ({model}, {input_})")
        lines.append("")
        lines.append(f"| pipeline | sw | metric | {seed_cols} |")
        lines.append(f"|---|---|---|{seed_sep}|")
        for pipeline in PIPELINES:
            for sw in SW_VALUES:
                for metric in METRICS:
                    vals = " | ".join(
                        fmt((cells[pipeline][group][sw][s] or {}).get(metric)) for s in seeds)
                    lines.append(f"| {pipeline} | {sw} | {METRIC_LABEL[metric]} | {vals} |")
        lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=Path("."),
                     help="repo root containing outputs/final_classifiers, "
                          "outputs/inductive/final_classifiers, outputs/data_splits, "
                          "and --seed-noise-root")
    ap.add_argument("--seed-noise-root", type=Path, default=Path("outputs/seed_noise"),
                     help="root under which outputs/seed_noise/{transductive,inductive}/"
                          "final_classifiers live (relative to --repo-root)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/preprocessed/lotss"),
                     help="directory containing labels_filtered.npy (relative to --repo-root)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4],
                     help="training-seed replicates to read, in table-column order")
    ap.add_argument("--baseline-seed", type=int, default=2,
                     help="which --seeds value is the already-existing replicate "
                          "(read from outputs/final_classifiers directly, no "
                          "training_seed_<N> subdirectory)")
    ap.add_argument("--out", type=Path, default=Path("outputs/logs/seed_noise/seed_noise.md"))
    args = ap.parse_args()

    repo_root = args.repo_root
    data_dir = repo_root / args.data_dir
    if not (data_dir / "labels_filtered.npy").is_file():
        sys.exit(f"ERROR: {data_dir / 'labels_filtered.npy'} not found")
    test_idx_path = repo_root / "outputs" / "data_splits" / "2" / f"cross_val_{FOLD}" / "test_idx.npy"
    if not test_idx_path.is_file():
        sys.exit(f"ERROR: {test_idx_path} not found")

    try:
        report = build_report(repo_root, args.seed_noise_root, data_dir, args.seeds, args.baseline_seed)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(report)
    print(f"Wrote {args.out} ({len(report)} bytes)")


if __name__ == "__main__":
    main()
