# results/

Small, reviewable evidence kept in git (JSON/Markdown only, no weights, no predictions):

| Folder | Content | Made by |
|---|---|---|
| `data/` | `audit.json` (duplicates/leakage found in the raw sets), `clean_report.json` (what the clean tables keep) | `scripts/prepare_data.sh` |
| `efficiency/` | parameters, active parameters, latency per config | `src/measure_efficiency.py` |

Put per-experiment summary tables here (for example `summary_DDI2025_e40.md` from
`src/summarize_runs.py`) once a run is final. Bulky outputs (checkpoints, per-sample
predictions, logs) live under `$MOEDDI_RUNS_DIR` and on the store, never in git.
