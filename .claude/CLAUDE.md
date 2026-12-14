# Project instructions for Claude Code

## SLURM log placement

Logs that should be kept go in a **subfolder** of `outputs/logs/`, never
loose at the top level — the user periodically clears loose files
directly under `outputs/logs/` (this already happened once, deleting the
labelfix retrain logs mid-investigation).

For the nested-CV seed-2 pipeline, use `outputs/logs/nested_v1/<stage>/`,
e.g.:
- `outputs/logs/nested_v1/preciseBN/`
- `outputs/logs/nested_v1/prod_heads/`
- `outputs/logs/nested_v1/prod_knn_rf/`

Rules for every job script you write or touch from now on:
1. Point `#SBATCH --output=`/`--error=` at the subfolder path, e.g.
   `#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/nested_v1/<stage>/%x-%A_%a.out`.
2. **`sbatch` does not create missing output directories** — if the
   directory in `--output`/`--error` doesn't exist at submission time,
   the job fails immediately with no log at all. Either:
   - note in the job's header comment that the directory must exist
     before submitting (e.g. "Run `mkdir -p outputs/logs/nested_v1/<stage>`
     before submitting this job"), and actually create it (a plain
     `mkdir -p`, not a job submission, is safe to do directly), or
   - add a one-line wrapper that creates it as part of handing the job
     over (e.g. `mkdir -p outputs/logs/nested_v1/<stage> && sbatch ...`).
3. When reorganizing an already-completed job's logs after the fact
   (e.g. moving them out of a loose top-level location once the job is
   done), move them into the matching subfolder rather than leaving them
   loose, consistent with this same rule.
