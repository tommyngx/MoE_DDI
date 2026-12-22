#!/usr/bin/env bash
# Build unseen-drug and scaffold split manifests for the three corpora.
# Usage: DATA=/path/to/MoE_DDI_data/Dataset bash scripts/make_splits.sh
# Manifests go to src/moeddi/configs/splits/ (small .npz + .json report with retained pairs, dropped
# fraction and per-class counts: read the .json before training on a manifest).
set -euo pipefail
: "${DATA:?set DATA to the Dataset folder that contains DDI2025, DeepDDI, DDI_FDA2026}"
SEED="${SEED:-2026}"
SPLITS=src/moeddi/configs/splits
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${SPLITS}"
config_for() {
  case "$1" in
    DDI2025) echo moeddi ;;
    DeepDDI) echo moeddi_deepddi ;;
    DDI_FDA2026) echo moeddi_ddi_fda2026 ;;
  esac
}
for corpus in DDI2025 DeepDDI DDI_FDA2026; do
  for strategy in unseen_drug scaffold; do
    echo "== ${corpus} ${strategy}"
    python -m moeddi make-split --config "$(config_for "${corpus}")" --data "${DATA}/${corpus}" \
      --strategy "${strategy}" --seed "${SEED}" --output "${SPLITS}/${corpus}_${strategy}_s${SEED}.npz"
  done
done
