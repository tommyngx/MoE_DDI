# T-DDI baseline

What the released T-DDI code does and how this repository relates to it. Source: the local copy
`Reference/tddi-main` (not tracked). The earlier audit log and change list were removed from this
file; they remain in the git history.

## Released configuration (confirmed from the code)

- Input: 3,780 numerical descriptors after dropping six identity columns by name.
- Active model path: `LayerNorm(3780) -> 7560 -> ReLU -> 7560 -> ReLU -> 178`.
- Loss: unweighted focal loss with `gamma=1.0`.
- Optimizer: AdamW, learning rate `9.4526e-5`, weight decay `1.5446e-4`.
- Schedule: cosine annealing with `T_max=50`; up to 200 epochs, patience 50.
- Protocol: concatenate the original train and validation sets, make three stratified folds,
  train one model per fold (best fold epoch by validation accuracy), average the class
  probabilities on the untouched test set.
- Paper full-test result: accuracy 0.9434, macro-F1 0.8452. The reported 0.9796 accuracy is only
  for the 87.91% high-confidence subset and must not be compared with a full-test score.

The released module reports 87,448,646 parameters because it still builds categorical
embedding/transformer parameters even though there are no categorical inputs; they are never
called. `TDDINumericalMLP` implements only the active 87,098,938-parameter path, so omitting
the dead branch changes neither logits nor gradients.

The repository holds no second predictive model: `TDDI_Model` wraps `TabTransformer`, whose
attention branch is inactive without categorical columns. The uncertainty estimator averages the
three fold members, LIME explains them, and PyBioMed computes descriptors.

## How this repository uses it

- `src/moeddi/configs/models/tddi.yaml` matches the active single-model settings above (seed 42, no input
  normalisation, because the model applies its own LayerNorm).
- On the clean tables, hybrids and dense controls start from a T-DDI trained on the same seed
  and split (`--tddi-pretrain`, see `GPU_RUNBOOK.md`); released checkpoints are not used because
  they were trained on the original split.
- Evaluation can average several checkpoints in one streaming pass and reports predictive
  entropy, ensemble variance, mutual information and a normalised-entropy confidence.

## Reproducing the paper's three-fold protocol (original CSVs, not the clean tables)

`moeddi.training.train` stays a single-model runner; `moeddi.training.tddi_cv` builds the three stratified folds over
train+validation, streams rows without duplicating CSV files, trains all members, averages
probabilities and writes the ensemble as `best.pt`:

```bash
python -m moeddi.training.tddi_cv --config tddi --data Dataset \
  --run-dir results/runs/tddi_paper_seed42
python -m moeddi.training.evaluate --config moeddi \
  --checkpoint results/runs/moeddi_seed42/best.pt results/runs/moeddi_seed43/best.pt \
  --run-dir results/runs/moeddi_ensemble
```

These commands read the original CSVs, whose splits contain duplicate and leaked pairs
(`results/data/audit.json`), so their numbers are comparable with the paper only, not with
clean-table runs. Three independent seeds on one split are not identical to T-DDI's CV folds. The
0.88 high-confidence threshold is frozen for the released T-DDI ensemble; MoE needs its own
development/OOF threshold. Two deviations remain: CSV training shuffles rows inside streaming
batches rather than with one global permutation, and the CV runner applies the frozen 0.88
threshold instead of regenerating the paper's OOF sweep.
