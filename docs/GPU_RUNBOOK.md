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

## Short version (the one line of work)

```bash
SMOKE=1 CLEAN=DDI2025 STD=<std> bash scripts/run_matrix.sh      # minutes: every config of group main runs a few steps on this machine
CLEAN=DDI2025 STD=<std> EPOCHS=<N> bash scripts/run_matrix.sh   # group main: 8 configs x 3 seeds = 24 runs
python -m moeddi.analysis.summarize_runs --tag DDI2025_e<N>     # the table, with head / medium / tail
CLEAN=DDI2025 STD=<std> EPOCHS=<N> bash scripts/run_explain.sh  # second task: small language models explain MoEDDI (pip install -r requirements-explain.txt)
```

On the DGX the cell `run_gpu.py` does the same: `SMOKE=1 GROUP=main` first, then
`GROUP=main EPOCHS=<N> SEEDS="2026 2027 2028" EXPLAIN=1`. The numbered steps below are the long
version with the other groups.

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
   `data_bound` (if true, feature building is the bottleneck: stop and fix that before launching),
   `features_built_on` (`cuda` = the 3,780 features are made on the GPU, checked against the CPU
   result at the start; `host` = the CPU path, see "Speed" below) and `host_ms_per_16384_pairs`
   (what the CPU path would cost, for comparison).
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
   Finished runs are skipped, so this also resumes after a disconnect (a run counts as finished
   when its `test_predictions.npz` exists; that file is written whole or not at all). `package1` = 9 configs
   x 3 seeds (every run picks its checkpoint by validation macro-F1: `SELECT=`). Checkpoints are deleted after predictions are saved (T-DDI and seed 2026 kept);
   set `PRUNE=0` to keep all (~0.4 GB each: weights only, no optimizer state).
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

## Speed (what a run does so that the GPU is not left waiting)

The feature path, the summed losses and metrics, the lean checkpoints, the figure and the YAML
writer change no number: on the CPU a run with and without them gives the same history, weights and
test metrics bit for bit (tests/test_engine_fast_paths.py, tests/test_device_features.py,
tests/test_metrics.py). The fused optimizer and the large evaluation batch act on CUDA only and
compute the same maths in another order of float operations, so a GPU run can differ from another
kind of GPU in the last digits, as any two GPU kinds do; they were not run on a GPU yet.

| What | Effect | Switch |
|---|---|---|
| The 3,780 pair features are built on the GPU from the 60 numbers per drug (same float64 arithmetic and rounding, then float32) | The CPU path needs 0.6 to 0.9 s per 16,384 pairs on one core: about 30 s per DDI2025 epoch, more than a fast GPU needs for the whole epoch. On the GPU it is a few small kernels for every 8 batches (one call builds 2,048 pairs). Without a CUDA GPU the same code runs on the CPU cores (about 2 s per DDI2025 epoch on an M1 Pro; an Apple GPU has no float64, so the numbers are made on the CPU and moved). The first 2,048 pairs are compared with the CPU path when training starts; a mismatch falls back to the CPU path and says so | `MOEDDI_DEVICE_FEATURES=off` (CPU path), `=on` (stop instead of falling back), or `data.device_features` in a config |
| Losses and metrics are summed on the GPU and read once per pass | No wait for the GPU after every step or batch (5 reads per training step and up to about 40 per validation batch before) | none |
| Validation and test passes use batches of 2,048 rows on a GPU | 80 instead of 640 batches per pass | `evaluation.batch_size` |
| Fused AdamW on CUDA | One pass over the weights instead of about ten | `training.fused_optimizer: false` |
| Checkpoints hold the weights only | 3 times smaller (Adam's two moment buffers were saved too, and nothing reads them); less time per save, less to copy to RDS | `training.save_optimizer_state: true` |
| The training figure is drawn every 5 epochs and at the end; `history.yaml` is written by the C YAML emitter | About 80 s less per 200-epoch run (measured on a Mac: figure 0.33 s per epoch, history file 0.4 s at epoch 200) | `training.plot_every_epochs` |
| The statistics of the tables are made once, then read | Runs that start together (`PARALLEL` in the DGX cell) would each make them | `python -m moeddi.training.train --clean DDI2025 --prepare-only` |

## Stop conditions (ask before continuing)
- Peak memory above ~85% of the GPU, or `data_bound: true`.
- T-DDI macro-F1 on clean DDI2025 far from the paper (0.83): the data change may explain a
  drop, but a collapse means a bug; check before spending the remaining hours.
- Any run where validation macro-F1 stays at epoch-0 level for all epochs (hybrid learned nothing).
