# GPU runbook (Colab T4 or any CUDA machine)

Status: every step below was smoke-tested on CPU with tiny budgets. **Nothing has been
timed on a GPU and no real run exists yet**; step 3 produces the timings that decide the budget.

## What goes where

| Item | Where it comes from |
|---|---|
| Code | `moeddi_code.tar.gz` (94 KB): unpack into `MyDrive/MoE_DDI` |
| Data | `moeddi_standard.tar.gz` (29 MB); both archives and `moeddi_pack.sha256` are made by `bash scripts/pack_standard.sh` into `data/standard_pack/`; put them in `MyDrive/MoE_DDI_pack` |
| **Weights** | **none are downloaded.** T-DDI is trained here first (stage 0). Released T-DDI checkpoints were trained on the original split, which contains rows that are test pairs in the clean split; warm-starting from them would leak. |
| Python deps | `pip install -r requirements.txt` (inside the code pack; RDKit is not needed, descriptors are in the pack) |

On the DGX (data on RDS, project folder `Research/AIDD`) skip steps 1 to 3 below and use two cells of
[toolkitdata](https://github.com/tommyngx/toolkitdata), folder `train/moeddi/`: `setup.py` on the CPU machine, then `run_gpu.py` on the GPU
machine (a short try first, then `EPOCHS=` from its preflight). `run_gpu.py` times the configs, stops on the stop conditions below, runs
`scripts/run_matrix.sh` for the `GROUP=` you give (`baselines` = step 4, `package1` = steps 4 and 5; `VARIANT=`, `CLEAN=`, `SEEDS=` as in step 7) and copies history, logs and weights to RDS `AIDD/runs`, `AIDD/models`, `AIDD/logs` every 5 to 10 epochs. The older single cell
`step2_get_on_dgx.py` only does the data part: it copies the pack from RDS, verifies it, unpacks it
to `/scratch/phenooa/data/MoE_DDI/data/standard`, updates the code and sets `MOEDDI_DATA_DIR` and
`MOEDDI_RUNS_DIR` (`/scratch/phenooa/runs`); then continue at step 3 by hand with `--std $MOEDDI_DATA_DIR/standard`. Summarise (step 6) after the runs
are on RDS, from a restored `/scratch/phenooa/runs` (`setup.py RESTORE=<tag>`) or from the Mac, reading `AIDD/runs`.

## Protocol (what "warm start" means)

For each dataset / split / seed: stage 0 trains **T-DDI**; stage 1 trains every MoE and dense
control **initialised from that same T-DDI** (`--tddi-pretrain`), backbone frozen 5 epochs
then trained at 0.2x learning rate, residual head zero-initialised. So every hybrid starts
exactly at T-DDI's validation score and the checkpoint rule keeps the best epoch, which can
be epoch 0 (= T-DDI). Consequences to report honestly:
- MoE and dense controls differ only in the residual branch (same backbone, same start).
- Hybrids get T-DDI's epochs **plus** their own; T-DDI alone does not. Compare at equal total
  epochs or state it.
- `no_global` and the standalone looped models cannot import a backbone; they train from
  scratch. `WARM=0` trains everything from scratch (run names get `_cold`) as a second protocol.

## Steps

1. **Environment** (once per session)
   ```bash
   pip -q install -r requirements.txt && export PYTHONPATH=$PWD/src   # from the project folder
   mkdir -p /content/std && sha256sum -c moeddi_pack.sha256 && tar -xzf moeddi_standard.tar.gz -C /content/std
   ```
2. **Leak check** (seconds; also part of step 3)
   ```bash
   python -m moeddi.build.make_standard_splits --std /content/std --check-only | tail -5
   ```
3. **Preflight and timing** (about 5 minutes; decides the epoch budget)
   ```bash
   python -m moeddi.training.gpu_preflight --clean DDI2025 --std /content/std --device cuda \
     --configs tddi moeddi residual_mlp --out results/gpu_timing.json
   ```
   Read: `epoch_minutes_estimate`, `peak_gpu_gb` (must be well under the card's memory),
   `data_bound` (if true, feature building is the bottleneck: stop and fix that before launching).
   `planning.hours_for_all_listed_configs_x_seeds` gives hours for 3 seeds at several epoch counts.
   Decision rule: pick `EPOCHS` so the whole package fits the session budget; note the
   configs say 200 epochs with early-stopping patience 50 and cosine period 50.
4. **Stage 0: T-DDI, 3 seeds**
   ```bash
   CLEAN=DDI2025 STD=/content/std EPOCHS=<N> bash scripts/run_matrix.sh baselines   # runs tddi AND moeddi
   ```
   (`baselines` = T-DDI then MoEDDI per seed; MoEDDI already warm-starts from its seed's T-DDI.)
5. **Stage 1: the controls**
   ```bash
   CLEAN=DDI2025 STD=/content/std EPOCHS=<N> bash scripts/run_matrix.sh package1
   ```
   Finished runs are skipped, so this also resumes after a disconnect. `package1` = 8 configs
   x 3 seeds. Checkpoints are deleted after predictions are saved (T-DDI and seed 2026 kept);
   set `PRUNE=0` to keep all (~0.4 GB each).
6. **Summarise**
   ```bash
   python -m moeddi.analysis.summarize_runs --tag DDI2025_e<N> --out results/summary_DDI2025_e<N>.md
   python -m moeddi.analysis.bootstrap_ci --a results/runs/tddi_DDI2025_e<N>_s2026/test_predictions.npz \
        --b results/runs/moeddi_DDI2025_e<N>_s2026/test_predictions.npz --out results/ci_s2026.json
   ```
7. **Next settings** (same two commands, `VARIANT=` set): `unseen_drug_one_s2026`, then
   `unseen_drug_both_s2026`; then `CLEAN=DeepDDI_86`, then `CLEAN=FDA_DDI_92` (random only).
   `scaling` and `looped` only after step 6 looks real.
8. **Save**: run the notebook from the Drive project folder so `results/` lives on Drive and survives a
   session reset (warm starts need the T-DDI checkpoints, which are never pruned).

## Stop conditions (ask before continuing)
- Peak memory above ~85% of the GPU, or `data_bound: true`.
- T-DDI macro-F1 on clean DDI2025 far from the paper (0.83): the data change may explain a
  drop, but a collapse means a bug; check before spending the remaining hours.
- Any run where validation macro-F1 stays at epoch-0 level for all epochs (hybrid learned nothing).
