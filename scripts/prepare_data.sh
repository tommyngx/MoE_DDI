#!/usr/bin/env bash
# One command from raw CSVs to leak-free tables. Safe to re-run; never touches Dataset/.
#   bash scripts/prepare_data.sh            # standardise + clean + check
#   bash scripts/prepare_data.sh check      # only re-check the written tables (fast)
# In a Colab/Jupyter cell:  !bash scripts/prepare_data.sh   (or run each step in its own cell)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$PWD/.venv/bin/python}"
[ -x "$PY" ] || PY=python3
cd src
if [ "${1:-all}" = "check" ]; then
  "$PY" make_standard_splits.py --std ../data/standard --check-only
  exit 0
fi
# Step 1: read metadata only (never the 19 GB feature columns) -> data/standard/pairs_*.parquet
"$PY" standardize.py --raw ../data/raw --out ../data/standard
# Step 2: dedupe, split by pair, keep splits consistent across datasets -> data/standard/clean/
"$PY" make_standard_splits.py --std ../data/standard
# Step 3: 60 per-drug descriptors (the 3,780 pair features are rebuilt per batch from these)
"$PY" compute_features.py --std ../data/standard
# Step 4: unseen-drug evaluation splits (variants) -> data/standard/clean/variants/
"$PY" make_variant_splits.py --std ../data/standard
echo "OK: no pair is in two splits, inside or across datasets. Report: data/standard/clean/clean_report.json"
