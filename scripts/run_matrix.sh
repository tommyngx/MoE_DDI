#!/usr/bin/env bash
# Train every configuration of one experiment group for several seeds, then dump
# per-sample test probabilities so that paired bootstrap CIs can be computed.
#
# Clean, leak-free tables (recommended; no CSV needed):
#   CLEAN=DDI2025 bash scripts/run_matrix.sh package1
#   CLEAN=DDI2025 VARIANT=unseen_drug_one_s2026 bash scripts/run_matrix.sh package1
# Original CSVs (legacy):
#   DATA=/path/to/Dataset/DDI2025 SEEDS="2026" bash scripts/run_matrix.sh controls
#
# groups:  main (default) | baselines | controls | package1 | scaling | looped | variants | all
#   main     = the one line of evidence of the paper, 8 configs x 3 seeds = 24 runs:
#              tddi (the published baseline), backbone_only (the fair reference: T-DDI
#              trained on, no new weight), moeddi (proposed), residual_mlp (dense, same size),
#              moeddi_uniform_router (no routing), moeddi_random_family (no named families),
#              looped_k1_residual and looped_k4_residual (does looping help the hybrid?)
#   variants = the earlier MoE designs (moeddi_legacy, moeddi_light), each from scratch with
#              its own recipe: a reference for "old against new", not recipe-matched with
#              package1. Not in it: tabtransformer.yaml (the T-DDI network with another
#              recipe, no other architecture) and bishop.yaml (not timed at full size yet)
#   package1 = tddi, moeddi, dense (same total), dense (same active), backbone only (no new
#              weights, same recipe), 4 router controls
#              = 9 configs x 3 seeds = 27 runs per dataset/setting
# options: MOEDDI_RUNS_DIR / MOEDDI_DATA_DIR (heavy folders elsewhere), PYTHON=path/to/python (default: python); SEEDS="2026 2027 2028" (default), DRY_RUN=1 (print only), STD=data/standard
#          VARIANT = "" | unseen_drug_one_s2026 | unseen_drug_both_s2026
#          EPOCHS=N      cap the epoch budget (configs say 200); decide it from gpu_preflight
#          SMOKE=1       check that every config of the group runs on this machine before
#                the real launch: 6 epochs of 2 steps (the backbone unfreezes at epoch 6),
#                512 validation rows, 512 dumped rows; run names get _smoke. Minutes, not hours
#          SELECT=macro_f1 (default) the validation metric that picks the checkpoint of EVERY
#                run, baseline included (tddi.yaml alone says accuracy; a baseline picked by
#                accuracy and a hybrid picked by macro-F1 are not comparable on macro-F1).
#                SELECT=accuracy puts _sel-accuracy in the run names
#          WARM=1 (default) hybrids and dense controls start from the T-DDI of the SAME seed,
#                dataset and split (T-DDI is trained first, here, never downloaded);
#                WARM=0 trains everything from scratch (run names get a _cold tag)
#          PRUNE=1 (default) delete best_*.pt after predictions are dumped, except T-DDI
#                (needed for warm starts) and seeds in KEEP_CKPT_SEEDS (default "2026")
set -euo pipefail
# code is importable without installing: `moeddi` lives in src/
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
SEEDS="${SEEDS:-2026 2027 2028}"
GROUP="${1:-main}"
# Heavy folders can live outside the checkout (RDS mount, scratch disk):
#   MOEDDI_DATA_DIR replaces data/, MOEDDI_RUNS_DIR replaces results/runs/  (see docs/STORAGE.md)
RUNS="${MOEDDI_RUNS_DIR:-results/runs}"
STD="${STD:-${MOEDDI_DATA_DIR:-data}/standard}"
SOURCE_ARGS=()
TAG=""
if [[ -n "${CLEAN:-}" ]]; then
  SOURCE_ARGS=(--clean "${CLEAN}" --clean-dir "${STD}")
  TAG="_${CLEAN}"
  if [[ -n "${VARIANT:-}" ]]; then SOURCE_ARGS+=(--clean-variant "${VARIANT}"); TAG="${TAG}_${VARIANT}"; fi
  CKPT_TAG="${CLEAN}"
elif [[ -n "${DATA:-}" ]]; then
  SOURCE_ARGS=(--data "${DATA}")
  CKPT_TAG="$(basename "${DATA}")"
  if [[ -n "${SPLIT:-}" ]]; then
    SOURCE_ARGS+=(--split-manifest "${SPLIT}"); TAG="_$(basename "${SPLIT}" .npz)"
  fi
else
  echo "set CLEAN=<DDI2025|DeepDDI_86|FDA_DDI_92> (or DATA=<csv folder>)"; exit 1
fi
WARM="${WARM:-1}"
PRUNE="${PRUNE:-1}"
KEEP_CKPT_SEEDS="${KEEP_CKPT_SEEDS:-2026}"
EPOCH_ARGS=()
if [[ -n "${EPOCHS:-}" ]]; then EPOCH_ARGS=(--epochs "${EPOCHS}"); TAG="${TAG}_e${EPOCHS}"; fi
DUMP_ARGS=()
if [[ -n "${SMOKE:-}" ]]; then
  EPOCH_ARGS=(--epochs 6 --max-steps-per-epoch 2 --max-eval-rows 512)
  DUMP_ARGS=(--max-rows 512)
  TAG="${TAG%_e${EPOCHS:-}}_smoke"
fi
if [[ "${WARM}" == "0" ]]; then TAG="${TAG}_cold"; fi
SELECT="${SELECT:-macro_f1}"
if [[ "${SELECT}" != "macro_f1" ]]; then TAG="${TAG}_sel-${SELECT}"; fi
run() { echo "+ $*"; [[ -n "${DRY_RUN:-}" ]] || "$@"; }

# Which T-DDI config initialises each config (empty = trained from scratch).
tddi_for() {
  case "$(basename "$1" .yaml)" in
    tddi|tddi_*) echo "" ;;
    moeddi_no_global|looped_k1|looped_k2|looped_k4|looped_k8|looped_k4_untied) echo "" ;;
    moeddi_legacy|moeddi_light|bishop|tabtransformer) echo "" ;;
    moeddi_s|residual_mlp_s) echo "$S/tddi_s.yaml" ;;
    moeddi_m|residual_mlp_m) echo "$S/tddi_m.yaml" ;;
    *) echo "$M/tddi.yaml" ;;
  esac
}

# config groups under src/moeddi/configs/ (a name like models/moeddi.yaml is enough for --config)
M=models; C=experiments/controls; S=experiments/scaling; L=experiments/looped
baselines=($M/tddi.yaml $M/moeddi.yaml)
dense=($M/residual_mlp.yaml $C/residual_mlp_active.yaml $C/backbone_only.yaml)
routers=($C/moeddi_random_family.yaml $C/moeddi_uniform_router.yaml
         $C/moeddi_dense_router.yaml $C/moeddi_no_global.yaml)
scaling=($S/tddi_s.yaml $S/moeddi_s.yaml $S/residual_mlp_s.yaml
         $S/tddi_m.yaml $S/moeddi_m.yaml $S/residual_mlp_m.yaml)
looped=($L/looped_k1.yaml $L/looped_k2.yaml $L/looped_k4.yaml
        $L/looped_k8.yaml $L/looped_k4_untied.yaml $L/looped_k4_residual.yaml
        $L/looped_k1_residual.yaml)
variants=($M/moeddi_legacy.yaml $M/moeddi_light.yaml)
main=($M/tddi.yaml $C/backbone_only.yaml $M/moeddi.yaml $M/residual_mlp.yaml
      $C/moeddi_uniform_router.yaml $C/moeddi_random_family.yaml
      $L/looped_k1_residual.yaml $L/looped_k4_residual.yaml)
case "${GROUP}" in
  main)      CONFIGS=("${main[@]}") ;;
  baselines) CONFIGS=("${baselines[@]}") ;;
  controls|package1) CONFIGS=("${baselines[@]}" "${dense[@]}" "${routers[@]}") ;;
  scaling)   CONFIGS=("${scaling[@]}") ;;
  looped)    CONFIGS=("${looped[@]}") ;;
  variants)  CONFIGS=("${variants[@]}") ;;
  all)       CONFIGS=("${baselines[@]}" "${dense[@]}" "${routers[@]}" "${scaling[@]}" "${looped[@]}"
                      "${variants[@]}") ;;
  *) echo "unknown group ${GROUP}"; exit 1 ;;
esac

for config in "${CONFIGS[@]}"; do
  name="$(basename "${config}" .yaml)"
  parent="$(tddi_for "${config}")"
  for seed in ${SEEDS}; do
    run_name="${name}${TAG}_s${seed}"
    # skip finished runs so an interrupted Colab session can simply be restarted
    if [[ -f "${RUNS}/${run_name}/test_predictions.npz" ]]; then echo "= done: ${run_name}"; continue; fi
    WARM_ARGS=()
    if [[ "${WARM}" == "1" && -n "${parent}" ]]; then
      pname="$(basename "${parent}" .yaml)"
      ckpt="${RUNS}/${pname}${TAG}_s${seed}/best_${CKPT_TAG}.pt"
      if [[ -z "${DRY_RUN:-}" && ! -f "${ckpt}" ]]; then
        echo "missing T-DDI checkpoint ${ckpt}: run the baselines group for this seed first"; exit 1
      fi
      WARM_ARGS=(--tddi-pretrain "${ckpt}")
    fi
    run "${PYTHON:-python}" -m moeddi.training.train --config "${config}" "${SOURCE_ARGS[@]}" --seed "${seed}" \
      --run-name "${run_name}" --selection-metric "${SELECT}" \
      ${EPOCH_ARGS[@]+"${EPOCH_ARGS[@]}"} ${WARM_ARGS[@]+"${WARM_ARGS[@]}"}
    run "${PYTHON:-python}" -m moeddi.training.dump_predictions --config "${config}" "${SOURCE_ARGS[@]}" \
      --checkpoint "${RUNS}/${run_name}/best_${CKPT_TAG}.pt" \
      --out "${RUNS}/${run_name}/test_predictions.npz" ${DUMP_ARGS[@]+"${DUMP_ARGS[@]}"}
    is_tddi=0; [[ "${name}" == tddi || "${name}" == tddi_* ]] && is_tddi=1
    if [[ "${PRUNE}" == "1" && "${is_tddi}" == "0" && " ${KEEP_CKPT_SEEDS} " != *" ${seed} "* ]]; then
      run rm -f "${RUNS}/${run_name}/best_${CKPT_TAG}.pt"
    fi
  done
done
