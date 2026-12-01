#!/bin/bash
#SBATCH --job-name=summarise_grid_seed1_test
#SBATCH --output=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.out
#SBATCH --error=/users/mbredber/p3_SUPLAT/outputs/logs/%x-%j.err
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --account=sk036
#SBATCH --mail-type=END
#SBATCH --mail-user=markus.bredberg@epfl.ch

# CPU-only: summarises the seed-1 --eval-test heads/supervised grids
# (grids_seed1_test/), selecting on test macro F1 (--metric test) rather
# than val. See scripts/summarise_grid_seed1.py. No --gres=gpu — the script
# never touches a GPU, even when building models to count trainable params.
#
# Also sanity-checks grids_seed1_test/ against the plain grids_seed1/ run
# (see jobs/sbatch_summarise_grid_seed1.sh): val_macro_f1 should be IDENTICAL
# between the two for a given config, since --eval-test only adds a test
# pass after training/val finish — it never changes training, early
# stopping, or val evaluation itself (train_head.py/train_supervised.py).
# A mismatch would mean something other than the test addition changed
# between the two runs (e.g. a stale/partial --overwrite rerun of one but
# not the other). That comparison needs grids_seed1/grid_summary.csv to
# already exist — run jobs/sbatch_summarise_grid_seed1.sh first if it doesn't.

export PERSIST_DIR=/capstor/store/cscs/ska/sk036/p3_SUPLAT

set -euo pipefail
: "${PERSIST_DIR:?Set PERSIST_DIR}"

VENV=/users/mbredber/p3_SUPLAT/.venv
PROJECT=/users/mbredber/p3_SUPLAT

source "${VENV}/bin/activate"
cd "${PROJECT}"
mkdir -p outputs/logs

echo "=== summarise_grid_seed1_test — $(date) ==="

python scripts/summarise_grid_seed1.py --grid-dir grids_seed1_test --metric test

GRID_TEST_DIR="${PERSIST_DIR}/outputs/grids_seed1_test"
GRID_VAL_DIR="${PERSIST_DIR}/outputs/grids_seed1"

echo ""
echo "=== grid_summary.csv (first 20 lines) ==="
head -n 20 "${GRID_TEST_DIR}/grid_summary.csv"

echo ""
echo "=== selection.json ==="
cat "${GRID_TEST_DIR}/selection.json"

echo ""
echo "=== table_selected.tex ==="
cat "${GRID_TEST_DIR}/table_selected.tex"

echo ""
echo "=== table_tied.tex ==="
cat "${GRID_TEST_DIR}/table_tied.tex"

echo ""
echo "=== val_macro_f1 cross-check vs. grids_seed1/ (val-only run), + n_test ==="
python - "${GRID_TEST_DIR}/grid_summary.csv" "${GRID_VAL_DIR}/grid_summary.csv" <<'PYEOF'
import csv
import sys

test_csv, val_csv = sys.argv[1], sys.argv[2]


def load_val_f1(path):
    with open(path, newline="") as f:
        return {row["config_name"]: float(row["val_macro_f1"]) for row in csv.DictReader(f)}


test_f1 = load_val_f1(test_csv)

try:
    val_f1 = load_val_f1(val_csv)
except FileNotFoundError:
    print(f"WARNING: {val_csv} not found — run jobs/sbatch_summarise_grid_seed1.sh "
          "first to cross-check val_macro_f1. Skipping the mismatch check.")
    val_f1 = None

if val_f1 is not None:
    # Config names are unique across heads AND supervised (heads names always
    # start with a hidden-layer tag like "lin_"/"h256_"/"h512-256_", which
    # supervised names never do), so matching on config_name alone is safe.
    common = set(test_f1) & set(val_f1)
    mismatches = [name for name in common if abs(test_f1[name] - val_f1[name]) > 1e-9]
    print(f"Compared {len(common)} configs present in both grids.")
    print(f"Mismatches (|val_macro_f1 diff| > 1e-9): {len(mismatches)}")

with open(test_csv, newline="") as f:
    n_test_values = {int(row["n_test"]) for row in csv.DictReader(f)}
print(f"Distinct n_test values: {sorted(n_test_values)}")
PYEOF

echo "=== Done — $(date) ==="
