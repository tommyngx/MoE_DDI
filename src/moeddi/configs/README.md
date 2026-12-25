# configs (src/moeddi/configs/)

They live inside the package, so `--config moeddi`, `--config models/moeddi` or a full path all work
(file names are unique; a test enforces it).

Configs inherit from each other: a file lists `extends: <path>` (or a list), is merged on top
of its parent, and only states what differs. Resolved values are identical to the former
single-file configs (checked key by key when this layout was introduced).

| Folder | Purpose |
|---|---|
| `models/` | One full definition per model family: `tddi`, `moeddi`, `residual_mlp`, `looped_moe`, `bishop`, `tabtransformer`, `moeddi_light`, `moeddi_legacy`. Runnable on their own. |
| `experiments/controls/` | Router and dense controls (a few lines each, `extends` a model) |
| `experiments/scaling/` | Size tiers; **generated** by `scripts/make_scaling_configs.py` |
| `experiments/looped/` | Looped-MoE variants (hypothesis, not evaluated) |
| `profiles/` | Per-dataset CSV profiles (DeepDDI, DDI-FDA2026) and `smoke.yaml` |
| `splits/` | Small split manifests (`.npz` + `.json`) written by `scripts/make_splits.sh` |

Add an experiment: create `experiments/<group>/<name>.yaml`

```yaml
extends: ../../models/moeddi.yaml
run_name: moeddi_my_idea
model:
  router_top_k: 1
```

Optional keys for speed (defaults suit every config; see "Speed" in `docs/GPU_RUNBOOK.md`):

| Key | Default | Meaning |
|---|---|---|
| `data.device_features` | `auto` | build the pair features on the training device (`on` stops if they differ from the CPU path, `off` uses the CPU path); `MOEDDI_DEVICE_FEATURES` overrides |
| `evaluation.batch_size` | batch size, or 2,048 on CUDA | rows per batch of a validation or test pass |
| `training.fused_optimizer` | `auto` | fused AdamW on CUDA |
| `training.save_optimizer_state` | `false` | keep Adam's state in `best_*.pt` (3 times the size; nothing reads it) |
| `training.plot_every_epochs` | `5` | draw `training_*.png` every N epochs and at the end |

Run name = file name; `scripts/run_matrix.sh` groups list these files. Use `src/moeddi/configs/local*.yaml`
for machine-specific overrides (git-ignored). Datasets are selected on the command line
(`--clean DDI2025`, `--data <csv folder>`), not in the config.
