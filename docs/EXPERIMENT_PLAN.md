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

Everything outside this line (size tiers, standalone looped models, the earlier MoE designs,
BiSHop, the three-fold T-DDI runner and three extra controls) was removed on 2026-12-26; it is
in the git history before that date.

## The runs (`scripts/run_matrix.sh`, group `main`, seeds 2026 2027 2028)

| Config | What it is | Parameters |
|---|---|---|
| `tddi` | the published baseline (numerical path of T-DDI) | 87.10M |
| `backbone_only` | T-DDI trained on from the same warm start with the hybrids' recipe, no new weight: the fair reference | 87.10M |
| `moeddi` | proposed: T-DDI path plus family experts with top-2 routing | 97.97M |
| `residual_mlp` | dense control of the same size (plain residual MLP) | 97.99M |
| `moeddi_uniform_router` | MoEDDI with every expert at 1/7: no routing | 97.97M |
| `moeddi_random_family` | MoEDDI with random descriptor subsets of the same sizes: no named families | 97.97M |
| `looped_k1_residual`, `looped_k4_residual` | T-DDI path plus a looped transformer over family tokens, 1 and 4 passes (**unevaluated hypothesis**) | 88.52M |

`baselines` (tddi and moeddi only) is a second group, for a first timing try.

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
  1/7). **Named families**: against `moeddi_random_family`. **Looping**: `looped_k4_residual`
  against `looped_k1_residual` (same weights, one pass).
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

1. **The code runs all 7 experts**, so latency is dense-compute latency. Do not report a
   sparse speed-up.
2. The looped hybrids are 9.4M parameters smaller than MoEDDI: compare them with each other
   (K = 4 against K = 1), not with MoEDDI as if size-matched.
3. DDI2025 lost ~31k rows to structural de-duplication; FDA kept 3%. New numbers will differ
   from the paper because the data changed, not because the model did.
4. Time per run is **not measured** on a GPU. The configs use up to 200 epochs; take the
   minutes per epoch from the preflight before choosing `EPOCHS`.
5. `tabtransformer.yaml` is the T-DDI network with another recipe (it is kept only because
   two dataset profiles extend it); it is not another architecture.

## Order of work

DDI2025 random split first (the four commands above). Then the unseen-drug variants
(`VARIANT=unseen_drug_one_s2026`, `unseen_drug_both_s2026`), then DeepDDI-86 and FDA-DDI-92
(random only; flag its size). Report macro-F1 mean +/- sd over 3 seeds with the head / medium /
tail columns, and a paired bootstrap between seed-matched dumps.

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

With **literature** (retrieval-augmented): texts put into `data/literature/` (see its README)
are split into passages; for each pair the passages that share the most telling words with the
drug names and the predicted interaction (BM25) are added to the record as L1, L2, L3, the
writers are told to use and cite them, and the check `grounded` verifies the citations (one
at least, none invented, some words shared with each cited passage). Without texts in the
folder the explanations carry no citation.

What this can show: how often a small model reports the classifier's output without changing
it, by model size, on tail classes and when the classifier is wrong. What it cannot show:
that the pharmacology is right, or that the families are the cause of the prediction (they
are the router's weights). No clinician has read these texts. Only DDI2025 has the sentences.

Not covered here: a pharmacology/RAG evidence base, expert review of explanations, commercial-tool
comparison, external-set validation beyond the splits above.
