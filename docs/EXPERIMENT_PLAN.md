# Experiment plan (clean tables)

Status: **built and smoke-tested, not run.** No result below exists yet. Numbers from the
poster/paper were produced on the original splits and are not comparable with anything run
from this plan (see "Data" below).

## Data

All runs use the leak-free tables from `bash scripts/prepare_data.sh` (rules, row counts and
classes per dataset: `data/README.md`). Settings (`VARIANT=`): random split (default),
`unseen_drug_one_s2026` (test pairs have at least one drug never seen in training),
`unseen_drug_both_s2026` (both drugs unseen; hardest). Unseen-drug variants are separate files, so
they can be cross-checked only within a dataset.

Protocol, GPU steps and stop conditions: `docs/GPU_RUNBOOK.md` (hybrids warm-start from the T-DDI
of the same seed; no external weights are used).

## The one line of work

1. `SMOKE=1 bash scripts/run_matrix.sh` : every config of the group runs for a few steps on the
   machine (minutes). Do this first on the GPU; it is the only check of the CUDA paths.
2. `EPOCHS=<N> bash scripts/run_matrix.sh` : group `main`, 8 configs x 3 seeds = 24 runs.
3. `python -m moeddi.analysis.summarize_runs --tag DDI2025_e<N>` and
   `python -m moeddi.analysis.bootstrap_ci` (MoEDDI against `backbone_only`, seed by seed).
4. `EPOCHS=<N> bash scripts/run_explain.sh` : the second task (explanations), below.

The other groups (`package1`, `scaling`, `looped`, `variants`) are extra evidence and not
needed for the paper's main claim.

## Run groups (`scripts/run_matrix.sh`, 3 seeds: 2026 2027 2028)

| Group | Configs | Question it answers |
|---|---|---|
| `package1` (9 configs, 27 runs per setting) | T-DDI; MoEDDI; dense, same total params; dense, same active params; backbone only (T-DDI trained on with the hybrids' recipe, no new weight); random family; uniform router; dense router; no global path | Is MoEDDI better than T-DDI **beyond what the extra training gives** (backbone only), better than a dense model of equal size, and do the named families and the routing matter? |
| `scaling` (6 configs incl. 2 T-DDI backbones, 18 runs) | MoEDDI and a matched dense at two smaller tiers (33M, 52M) | Is there a size where MoE stops paying off? (largest tier = `package1`) |
| `looped` (7 configs, 21 runs) | looped K = 1, 2, 4, 8, untied; with the T-DDI path: K = 4 and its K = 1 control | Does looping help, alone and inside the hybrid (K = 4 against K = 1, same weights)? **Unevaluated hypothesis.** |
| `variants` (2 configs, 6 runs) | `moeddi_legacy` (family experts and a generalist, no T-DDI path, class-weighted focal loss), `moeddi_light` (shared trunk, dense routing) | Where do the earlier MoE designs stand on the clean tables? Each keeps its own recipe and trains from scratch: a reference, not a matched comparison. |

Parameter counts (measured by `moeddi.analysis.measure_efficiency`, saved in `results/efficiency/efficiency_ddi2025.json`):

| Config | Total | Active if sparse |
|---|---|---|
| T-DDI | 87.10M | 87.10M |
| MoEDDI (top-2 of 7) | 97.97M | 92.80M |
| Dense, same total | 97.99M | 97.99M |
| Dense, same active | 92.80M | 92.80M |
| MoEDDI tier m / dense m | 51.89M / 51.89M | 48.29M |
| MoEDDI tier s / dense s | 33.32M / 33.31M | 31.10M |

## What is compared with what (read before writing a claim)

- **Every run picks its checkpoint by validation macro-F1** (`SELECT=macro_f1` in
  `scripts/run_matrix.sh`, the baseline included). `tddi.yaml` alone says accuracy, as the
  release did; a baseline picked by accuracy against hybrids picked by macro-F1 would hand the
  hybrids a macro-F1 advantage that no architecture earned.
- **"Better than T-DDI" is read against `backbone_only`, not against `tddi`.** A hybrid starts
  from the trained T-DDI of its seed and trains again for as many epochs, with another recipe
  (learning rate x 0.2 on the backbone, clipping, mixed precision), and epoch 0 (= T-DDI) is one
  of the checkpoints it can pick, so on validation it cannot be worse than T-DDI. `backbone_only`
  gets exactly that treatment and has no new weight: what a hybrid has over it is the gain of
  the added branch.
- **Routing**: MoEDDI against `moeddi_uniform_router` (same weights and paths, every expert
  1/7) and `moeddi_dense_router`. **Named families**: against `moeddi_random_family`.
- **`residual_mlp` is not a like-for-like dense MoEDDI.** Its residual reads the raw input
  only; MoEDDI's residual also reads the backbone's last hidden layer (through
  `tddi_projection`). A gain of MoEDDI over `residual_mlp` can come from that extra head on the
  backbone. Claim "MoE beats dense" only if `moeddi_uniform_router` loses as well.
- **The long tail is small in the test set.** Clean DDI2025, random split: 42 of the 178
  classes have fewer than 20 training rows (438 rows, 0.1 % of training) and together 145 test
  rows; 42 more have 20 to 100 (616 test rows); the other 94 hold 99.5 % of the data. Macro-F1
  gives each class the same weight, so almost half of it rests on 761 test rows. Report the
  head / medium / tail columns of `moeddi.analysis.summarize_runs` and the intervals of
  `moeddi.analysis.bootstrap_ci` (both use the training rows per class stored in
  `test_predictions.npz`), over 3 seeds; a tail difference without an interval is not a result.

## Caveats to keep in mind (and in the paper)

0. Not in any group: `tabtransformer.yaml` builds the same network as `tddi.yaml` (87.1M
   parameters) with another recipe (learning rate 5e-5, 500 epochs, mixed precision), so it is
   not another architecture; `bishop.yaml` passes its unit tests but one training step at full
   size did not finish in 10 minutes on a laptop CPU, so time it on the GPU before queuing it.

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

Run steps 3 to 7 of `docs/GPU_RUNBOOK.md` in that order: calibrate time, `package1` on DDI2025,
then the unseen-drug variants, then DeepDDI-86 and FDA-DDI-92 (random only; flag its size).
Report macro-F1 mean +/- sd over 3 seeds, with a paired bootstrap (`moeddi.analysis.bootstrap_ci`) between
models on seed-matched dumps. Then, only if `package1` shows a real MoE gain, `scaling` and
`looped`. Finally per-class analysis (rare vs head classes) from `test_predictions.npz` and
routing statistics (which family each class uses) for the interpretability section.

## Second task: explanations by small language models (unevaluated)

`python -m moeddi.explain` (or `scripts/run_explain.sh`) takes a trained model and, for 200
test pairs (a third each from head, medium and tail classes as far as they have test rows):

1. builds an **evidence record**: the two drug names, the predicted interaction as a sentence
   (the 178 sentences of the T-DDI release), its probability, the next two candidates and, for
   MoEDDI, the descriptor families the router weighted;
2. lets each **writer** turn the record into two or three sentences: a fixed template (no
   language model, the reference) and three small open models (0.36, 1.5 and 3.8 billion
   weights; greedy decoding);
3. **scores** every text against its record: both names, the predicted effect and its
   direction, the families (the top one named, none invented), the percentages, and no dose
   or advice words. A text that passes all of them counts as faithful.

What this can show: how often a small model reports the classifier's output without changing
it, by model size, on tail classes and when the classifier is wrong. What it cannot show:
that the pharmacology is right, or that the families are the cause of the prediction (they
are the router's weights). No clinician has read these texts. Only DDI2025 has the sentences.

Not covered here: a pharmacology/RAG evidence base, expert review of explanations, commercial-tool
comparison, external-set validation beyond the splits above.
