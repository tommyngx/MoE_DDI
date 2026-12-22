# Experiment plan (clean tables)

Status: **built and smoke-tested, not run.** No result below exists yet. Numbers from the
poster/paper were produced on the original splits and are not comparable with anything run
from this plan (see "Data" below).

## Data

All runs use the leak-free tables from `bash scripts/prepare_data.sh`
(details in `data/README.md`): one row per (pair, label), splits decided per pair, a pair
keeps the same split in every dataset, 3,780 T-DDI features rebuilt from 60 per-drug
descriptors (verified against the released DDI2025 CSVs).

| Dataset | Rows | Classes in train | Note |
|---|---|---|---|
| DDI2025 | 836,949 | 178 | main benchmark |
| DeepDDI-86 | 185,171 | 83-86 | 63% of its pairs are also in DDI2025 (same split in both) |
| FDA-DDI-92 | 12,774 | 90 | only ~3% of the published 399,021 rows were distinct; small and noisy |

Settings (`VARIANT=`): random split (default), `unseen_drug_one_s2026` (test pairs have at
least one drug never seen in training), `unseen_drug_both_s2026` (both drugs unseen; hardest).
Unseen-drug variants are separate files, so they can be cross-checked only within a dataset.

Protocol, GPU steps and stop conditions: `docs/GPU_RUNBOOK.md` (hybrids warm-start from the T-DDI
of the same seed; no external weights are used).

## Run groups (`scripts/run_matrix.sh`, 3 seeds: 2026 2027 2028)

| Group | Configs | Question it answers |
|---|---|---|
| `package1` (8 configs, 24 runs per setting) | T-DDI; MoEDDI; dense, same total params; dense, same active params; random family; uniform router; dense router; no global path | Is MoEDDI better than a dense model of equal size, and is the gain from learned routing over named descriptor families, or just from extra capacity? |
| `scaling` (6 configs incl. 2 T-DDI backbones, 18 runs) | MoEDDI and a matched dense at two smaller tiers (33M, 52M) | Is there a size where MoE stops paying off? (largest tier = `package1`) |
| `looped` (6 configs, 18 runs) | looped K = 1, 2, 4, 8, untied, residual | Does looping help? **Unevaluated hypothesis.** |

Parameter counts (measured by `src/measure_efficiency.py`, saved in `results/efficiency/efficiency_ddi2025.json`):

| Config | Total | Active if sparse |
|---|---|---|
| T-DDI | 87.10M | 87.10M |
| MoEDDI (top-2 of 7) | 97.97M | 92.80M |
| Dense, same total | 97.99M | 97.99M |
| Dense, same active | 92.80M | 92.80M |
| MoEDDI tier m / dense m | 51.89M / 51.89M | 48.29M |
| MoEDDI tier s / dense s | 33.32M / 33.31M | 31.10M |

## Caveats to keep in mind (and in the paper)

1. **Active parameters are analytical.** The code runs all 7 experts, so measured latency is
   dense-compute latency. Do not report a sparse speed-up until a sparse path exists.
2. **Total vs active differ by only 5%** (the 85.8M backbone dominates), so the two dense
   controls will behave almost the same. Expect that, and say so.
3. `no_global` has 7.7M parameters and standalone `looped_k1..k8` and `k4_untied` have 1.4M-3.0M (only `k4_residual` is
   88.5M): they are ablations, not size-matched comparisons. Don't read them as "dense vs MoE".
4. Looped-MoE has no per-expert loop yet (configs loop a shared block over the whole input);
   the proposed "loop inside each expert" model is not implemented.
5. DDI2025 lost ~31k rows to structural de-duplication; FDA kept 3%. New numbers will differ
   from the paper because the data changed, not because the model did.
6. Time per run is **not measured**. The configs use up to 200 epochs; calibrate with the
   2-epoch probe in `notebooks/run_experiments.ipynb` before launching 24+ runs.

## Order of work

0. Calibrate time on DDI2025 (2 epochs of T-DDI); fix the epoch budget.
1. `CLEAN=DDI2025 bash scripts/run_matrix.sh package1`: 24 runs. Report macro-F1 mean +/- sd
   over 3 seeds; paired bootstrap (`src/bootstrap_ci.py`) between models on seed-matched dumps.
2. Same group with `VARIANT=unseen_drug_one_s2026`, then `..._both_s2026`.
3. DeepDDI-86 (random + unseen_one), then FDA-DDI-92 (random only; flag its size).
4. `scaling`, then `looped` only if step 1 shows a real MoE gain.
5. Per-class analysis (rare vs head classes) from `test_predictions.npz`; routing statistics
   (which family each class uses) for the interpretability section.

Not covered here: pharmacology/RAG evidence base, explanation review, commercial-tool
comparison, external-set validation beyond the splits above.
