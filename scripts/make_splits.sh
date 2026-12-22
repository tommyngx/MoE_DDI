#!/usr/bin/env bash
# Build unseen-drug and scaffold split manifests for the three corpora.
# Usage: DATA=/path/to/MoE_DDI_data/Dataset bash scripts/make_splits.sh
# Manifests go to configs/splits/ (small .npz + .json report with retained pairs, dropped
# fraction and per-class counts: read the .json before training on a manifest).
set -euo pipefail
: "${DATA:?set DATA to the Dataset folder that contains DDI2025, DeepDDI, DDI_FDA2026}"
SEED="${SEED:-2026}"
mkdir -p configs/splits
config_for() {
  case "$1" in
    DDI2025) echo configs/models/moeddi.yaml ;;
    DeepDDI) echo configs/profiles/moeddi_deepddi.yaml ;;
    DDI_FDA2026) echo configs/profiles/moeddi_ddi_fda2026.yaml ;;
  esac
}
for corpus in DDI2025 DeepDDI DDI_FDA2026; do
  for strategy in unseen_drug scaffold; do
    echo "== ${corpus} ${strategy}"
    python src/cli.py make-split --config "$(config_for "${corpus}")" --data "${DATA}/${corpus}" \
      --strategy "${strategy}" --seed "${SEED}" --output "configs/splits/${corpus}_${strategy}_s${SEED}.npz"
  done
done
