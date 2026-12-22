#!/usr/bin/env bash
# One command from raw CSVs to leak-free tables. Safe to re-run; never touches Dataset/.
#   bash scripts/prepare_data.sh            # standardise + clean + check
#   bash scripts/prepare_data.sh check      # only re-check the written tables (fast)
# Data lives in $MOEDDI_DATA_DIR (default: ./data); see docs/STORAGE.md.
# In a Colab/Jupyter cell:  !bash scripts/prepare_data.sh   (or run each step in its own cell)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
DATA="${MOEDDI_DATA_DIR:-$ROOT/data}"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY=python3
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [ "${1:-all}" = "check" ]; then
  "$PY" -m moeddi.build.make_standard_splits --std "$DATA/standard" --check-only
  exit 0
fi
# Step 1: read metadata only (never the 19 GB feature columns) -> standard/pairs_*.parquet
"$PY" -m moeddi.build.standardize --raw "$DATA/raw" --out "$DATA/standard"
# Step 2: dedupe, split by pair, keep splits consistent across datasets -> standard/clean/
"$PY" -m moeddi.build.make_standard_splits --std "$DATA/standard"
# Step 3: 60 per-drug descriptors (the 3,780 pair features are rebuilt per batch from these)
"$PY" -m moeddi.build.compute_features --std "$DATA/standard"
# Step 4: unseen-drug evaluation splits (variants) -> standard/clean/variants/
"$PY" -m moeddi.build.make_variant_splits --std "$DATA/standard"
# Small, reviewable evidence of what was built is kept in git (results/data/).
mkdir -p "$ROOT/results/data"
cp "$DATA/standard/audit.json" "$DATA/standard/clean/clean_report.json" "$ROOT/results/data/"
echo "OK: no pair is in two splits, inside or across datasets. Report: results/data/clean_report.json"
