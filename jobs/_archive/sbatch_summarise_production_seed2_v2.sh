#!/bin/bash
#SBATCH --job-name=summarise_production_seed2_v2
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:02:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises outputs/production_seed2_v2/ (jobs/sbatch_prod_heads_seed2_v2.sh
# + jobs/sbatch_prod_supervised_seed2_v2.sh results) into long.csv/means.csv/
# paired.csv/table_seed2_selected.tex under outputs/production_seed2_v2/summary/,
# via scripts/summarise_production_seed2.py --prod-dir production_seed2_v2.
# paired.csv holds the Appendix-B-style Nadeau & Bengio corrected paired
# comparisons (src/suplat/eval/paired_stats.py) -- see
# scripts/sanity_check_paired_stats.py for a reproduction check against the
# paper's own Fig. B.1 numbers.
#
# Then plots scripts/plot_forest_seed2.py --prod-dir production_seed2_v2,
# reading that paired.csv, to
# outputs/production_seed2_v2/summary/paired_comparisons_forest.pdf.
#
# Then plots scripts/plot_encoder_vs_projection.py --prod-dir production_seed2_v2,
# reading the summariser's input_comparison.csv, to
# outputs/production_seed2_v2/summary/encoder_vs_projection_dumbbell.pdf.
#
# No --gres=gpu — just reads JSON/CSV and writes CSV/PDF figures.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_production_seed2_v2 — $(date) ==="

python scripts/summarise_production_seed2.py --prod-dir production_seed2_v2

echo ""
echo "=== plot_forest_seed2 — $(date) ==="

python scripts/plot_forest_seed2.py --prod-dir production_seed2_v2

echo ""
echo "=== plot_encoder_vs_projection — $(date) ==="

python scripts/plot_encoder_vs_projection.py --prod-dir production_seed2_v2

echo "=== Done — $(date) ==="
