# Repository map

| Path | What it is |
|---|---|
| `src/moeddi/` | The Python package. `core/` config, schema, storage roots; `data/` streaming CSV, clean-table reader (`clean_data`), preprocessing, splits; `build/` clean-data pipeline (`standardize` → `make_standard_splits` → `compute_features` → `make_variant_splits`, `hf_fetch`); `models/` (`networks.py` holds MoEDDI and the baselines); `training/` (`engine`, `train`, `evaluate`, `dump_predictions`, `gpu_preflight`); `analysis/` (`summarize_runs`, `bootstrap_ci`, `measure_efficiency`, metrics, plots); `explain/` (second task: evidence records, literature passages, language-model writers, faithfulness checks) |
| `src/moeddi/configs/` | Inheriting configs (`extends:`): `models/`, `experiments/{controls,looped}/`, `profiles/`, and `splits/` (small split manifests); `--config moeddi` is enough; see its `README.md` |
| `scripts/` | `prepare_data.sh`, `run_matrix.sh`, `pack_standard.sh`, `run_explain.sh`, `sync_store.sh` (store + checksums), `make_splits.sh` |
| `tests/` | pytest suite (`python -m pytest`) |
| `notebooks/` | `run_experiments.ipynb` (Colab runner); `misc/` holds an unrelated demo |
| `results/` | tracked: data audits, efficiency, summary tables. `results/runs/` (logs, predictions, weights) is not tracked |
| `data/` | only `README.md` is tracked; `raw/`, `standard/`, `standard_pack/` live on the store (raw DDI2025, DeepDDI and FDA come from Hugging Face) |
| `docs/` | `STORAGE.md` (where things live), `EXPERIMENT_PLAN.md`, `GPU_RUNBOOK.md`, `TDDI_BASELINE.md` |
| `AGENTS.md` | rules for coding agents (data safety, fairness, architecture) |
| `README.md` | placeholder; filled in when the paper is published |
| `requirements.txt`, `requirements-dev.txt`, `pyproject.toml` | dependencies (runtime / plus pytest, ruff, scikit-learn, RDKit); `pyproject.toml` also holds the ruff and pytest settings and marks the project root |
| `.github/workflows/ci.yml` | ruff + pytest on every push |

What is tracked, what lives on the store, and what stays on this machine (`Reference/`: baseline
code, `paper/`, `skills/`): `docs/STORAGE.md`.

Install: `pip install -r requirements.txt && pip install -e . --no-deps` (dev: `requirements-dev.txt`).
Quick start (clean, leak-free tables): `bash scripts/prepare_data.sh`, then
`python -m moeddi.training.train --config moeddi --clean DDI2025`. Heavy folders can sit
elsewhere: `MOEDDI_DATA_DIR`, `MOEDDI_RUNS_DIR`.
