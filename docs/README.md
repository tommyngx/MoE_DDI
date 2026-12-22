# Repository map

| Path | What it is |
|---|---|
| `src/` | All Python modules (flat, no package, per `AGENTS.md`). Models: `models.py`. Clean-data pipeline: `standardize` → `make_standard_splits` → `compute_features` → `make_variant_splits`; training source `clean_data`; storage roots `storage`; tools `train`, `dump_predictions`, `summarize_runs`, `bootstrap_ci`, `gpu_preflight`, `measure_efficiency` |
| `configs/` | Inheriting configs (`extends:`): `models/`, `experiments/{controls,scaling,looped}/`, `profiles/`, and `splits/` (small split manifests); see `configs/README.md` |
| `scripts/` | `prepare_data.sh`, `run_matrix.sh`, `pack_standard.sh`, `sync_store.sh` (store + checksums), `src/hf_fetch.py` (raw sets from Hugging Face), `make_scaling_configs.py`, `make_splits.sh`, `upload_to_rds.sh` |
| `tests/` | pytest suite (`make test`) |
| `notebooks/` | `run_experiments.ipynb` (Colab runner); `misc/` holds an unrelated demo |
| `results/` | tracked: data audits, efficiency, summary tables. `results/runs/` (logs, predictions, weights) is not tracked |
| `data/` | only `README.md` is tracked; `raw/`, `standard/`, `standard_pack/` live on the store (raw DDI2025, DeepDDI and FDA come from Hugging Face) |
| `docs/` | `STORAGE.md` (where things live), `EXPERIMENT_PLAN.md`, `GPU_RUNBOOK.md`, `TDDI_BASELINE.md` |
| `AGENTS.md` | rules for coding agents (data safety, fairness, architecture) |
| `README.md` | placeholder; filled in when the paper is published |
| `Makefile`, `.github/workflows/ci.yml` | `make check` = ruff + pytest, also run by CI |

What is tracked, what lives on the store, and what stays on this machine (`Reference/`: baseline
code, `paper/`, `skills/`): `docs/STORAGE.md`.

Quick start (clean, leak-free tables): `bash scripts/prepare_data.sh`, then
`python src/train.py --config configs/models/moeddi.yaml --clean DDI2025`. Heavy folders can sit
elsewhere: `MOEDDI_DATA_DIR`, `MOEDDI_RUNS_DIR`.
