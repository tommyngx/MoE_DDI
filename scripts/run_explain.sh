#!/usr/bin/env bash
# Second task: explain the predictions of one trained model with small language models and
# score every text against the model's own evidence (python -m moeddi.explain).
#
#   CLEAN=DDI2025 EPOCHS=40 bash scripts/run_explain.sh          # the moeddi run of seed 2026
#
# It reads the run that scripts/run_matrix.sh made with the same CLEAN / VARIANT / EPOCHS /
# SMOKE (its checkpoint is kept for seed 2026) and writes <run>/explain/summary.md.
# options: MODEL=moeddi (config name)   SEED=2026   COUNT=200 (test pairs)
#          WRITERS="template hf:<model id> ..." (default: the template and three small open
#          models, see src/moeddi/explain/lm.py; they need `pip install -r
#          requirements-explain.txt` and are downloaded from Hugging Face on first use)
#          SMOKE=1  the run of a smoke matrix, 20 pairs, template only unless WRITERS is set
#          RUN_NAME=<folder> to name the run yourself; OUT=<folder> for the results (default
#          <run>/explain); STD, MOEDDI_RUNS_DIR, PYTHON as in run_matrix.sh.
#          LITERATURE=<folder of texts to cite> (default <data>/literature, see
#          data/literature/README.md). Only DDI2025 has the sentences of the interaction types.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
RUNS="${MOEDDI_RUNS_DIR:-results/runs}"
STD="${STD:-${MOEDDI_DATA_DIR:-data}/standard}"
CLEAN="${CLEAN:-DDI2025}"
if [[ "${CLEAN}" != "DDI2025" ]]; then echo "explanations need CLEAN=DDI2025"; exit 1; fi
MODEL="${MODEL:-moeddi}"
TAG="_${CLEAN}"
VARIANT_ARGS=()
if [[ -n "${VARIANT:-}" ]]; then TAG="${TAG}_${VARIANT}"; VARIANT_ARGS=(--clean-variant "${VARIANT}"); fi
if [[ -n "${SMOKE:-}" ]]; then TAG="${TAG}_smoke"; elif [[ -n "${EPOCHS:-}" ]]; then TAG="${TAG}_e${EPOCHS}"; fi
RUN_NAME="${RUN_NAME:-${MODEL}${TAG}_s${SEED:-2026}}"
CHECKPOINT="${RUNS}/${RUN_NAME}/best_${CLEAN}.pt"
if [[ ! -f "${CHECKPOINT}" ]]; then echo "no checkpoint ${CHECKPOINT} (run_matrix.sh keeps it for seed 2026)"; exit 1; fi
COUNT="${COUNT:-200}"
WRITER_ARGS=()
if [[ -n "${WRITERS:-}" ]]; then read -r -a chosen <<< "${WRITERS}"; WRITER_ARGS=(--writers "${chosen[@]}")
elif [[ -n "${SMOKE:-}" ]]; then WRITER_ARGS=(--writers template); fi
if [[ -n "${SMOKE:-}" ]]; then COUNT="${COUNT_SMOKE:-20}"; fi
OUT_ARGS=()
if [[ -n "${OUT:-}" ]]; then OUT_ARGS=(--out "${OUT}"); fi
if [[ -n "${LITERATURE:-}" ]]; then OUT_ARGS+=(--literature "${LITERATURE}"); fi
echo "+ explain ${RUN_NAME} (${COUNT} pairs)"
"${PYTHON:-python}" -m moeddi.explain --config "${MODEL}" --checkpoint "${CHECKPOINT}" \
  --clean-dir "${STD}" ${VARIANT_ARGS[@]+"${VARIANT_ARGS[@]}"} --count "${COUNT}" \
  ${WRITER_ARGS[@]+"${WRITER_ARGS[@]}"} ${OUT_ARGS[@]+"${OUT_ARGS[@]}"}
