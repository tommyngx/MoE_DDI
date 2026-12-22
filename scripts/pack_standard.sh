#!/usr/bin/env bash
# Pack everything training needs (clean tables, per-drug descriptors, variants, feature
# names) into one small archive for Colab/RDS/HF, plus a SHA256 file. The 19 GB CSVs are
# NOT needed any more. Output: $MOEDDI_DATA_DIR/standard_pack/{moeddi_standard,moeddi_code}.tar.gz + moeddi_pack.sha256
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
DATA="${MOEDDI_DATA_DIR:-$ROOT/data}"
bash scripts/prepare_data.sh check > /dev/null   # refuse to pack tables that fail the leak check
mkdir -p "$DATA/standard_pack"
cd "$DATA/standard"
tar -czf ../standard_pack/moeddi_standard.tar.gz \
  feature_names.txt drug_descriptors.parquet drugs.parquet audit.json label_vocab_*.json \
  clean/pairs_*.parquet clean/clean_report.json clean/variants
cd "$ROOT"
# code only: no Dataset/, data/, results/runs/, Reference/ (big or not needed on the GPU machine)
tar -czf "$DATA/standard_pack/moeddi_code.tar.gz" --exclude='__pycache__' \
  src scripts notebooks tests pyproject.toml requirements.txt requirements-dev.txt docs
cd "$DATA/standard_pack"
shasum -a 256 moeddi_standard.tar.gz moeddi_code.tar.gz > moeddi_pack.sha256
ls -lh moeddi_*.tar.gz && cat moeddi_pack.sha256
