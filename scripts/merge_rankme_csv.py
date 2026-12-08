"""
merge_rankme_csv.py — concatenates the per-backbone RankMe CSV rows
written by scripts/compute_rankme_before_after.py (one file per array
task, to avoid concurrent-write corruption) into a single summary CSV,
sorted by key for a stable diff-able order.

Usage:
    python scripts/merge_rankme_csv.py \\
        --rows-dir outputs/logs/nested_v1/preciseBN/rankme_rows \\
        --out-csv outputs/logs/nested_v1/preciseBN/rankme_summary.csv
"""
import argparse
import csv
import sys
from pathlib import Path

from compute_rankme_before_after import FIELDNAMES


def merge(rows_dir, out_csv, expected_count=None):
    row_files = sorted(rows_dir.glob("*.csv"))
    if not row_files:
        sys.exit(f"ERROR: no row CSVs found under {rows_dir}")
    if expected_count is not None and len(row_files) != expected_count:
        print(f"WARNING: found {len(row_files)} row file(s), expected {expected_count} "
              "-- some backbones may not have finished yet.")

    rows = []
    for p in row_files:
        with open(p) as fh:
            reader = csv.DictReader(fh)
            rows.extend(list(reader))
    rows.sort(key=lambda r: r["key"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows-dir", required=True, type=Path)
    ap.add_argument("--out-csv", required=True, type=Path)
    ap.add_argument("--expected-count", type=int, default=95,
                     help="Warn (not error) if fewer row files than this are found "
                          "(default: 95, the full precise-BN backbone set).")
    args = ap.parse_args()

    rows = merge(args.rows_dir, args.out_csv, args.expected_count)
    print(f"Wrote {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
