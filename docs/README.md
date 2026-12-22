# Repository map

| Path | What it is |
|---|---|
| `src/` | All Python modules (flat, no package, per `AGENT_INSTRUCTIONS.md`). Models: `models.py`. Clean-data pipeline: `standardize` → `make_standard_splits` → `compute_features` → `make_variant_splits`; training source `clean_data`; storage roots `storage`; tools `train`, `dump_predictions`, `summarize_runs`, `bootstrap_ci`, `gpu_preflight`, `measure_efficiency` |
| `configs/` | Inheriting configs (`extends:`): `models/`, `experiments/{controls,scaling,looped}/`, `profiles/`; see `configs/README.md` |
| `scripts/` | `prepare_data.sh`, `run_matrix.sh`, `pack_standard.sh`, `sync_store.sh` (store + checksums), `make_scaling_configs.py`, `make_splits.sh`, `upload_to_rds.sh` |
| `tests/` | pytest suite (`make test`) |
| `notebooks/` | `run_experiments.ipynb` (Colab runner); `misc/` holds an unrelated demo |
| `results/` | small, tracked evidence (data audits, efficiency, final summary tables) |
| `splits/` | small split manifests for the CSV pipeline |
| `data/README.md` | data layout and rules; the data itself is not in git |
| `docs/` | `STORAGE.md` (where things live), `EXPERIMENT_PLAN.md`, `GPU_RUNBOOK.md`, `TDDI_AUDIT.md` |
| `AGENT_INSTRUCTIONS.md` | rules for coding agents (data safety, fairness, architecture) |
| `Makefile`, `.github/workflows/ci.yml` | `make check` = ruff + pytest, also run by CI |

Never tracked (kept on the store, see `docs/STORAGE.md`): `Dataset/`, everything in `data/`
except its README, `runs/` and all weights, `external_data/`, `hf_download/`, `Reference/`.
Held back for now: `poster/`, `showcase/`, the workshop paper folder (stale numbers).

Quick start (clean, leak-free tables): `bash scripts/prepare_data.sh`, then
`python src/train.py --config configs/models/moeddi.yaml --clean DDI2025`. Heavy folders can sit
elsewhere: `MOEDDI_DATA_DIR`, `MOEDDI_RUNS_DIR`.
