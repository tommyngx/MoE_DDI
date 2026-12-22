# results/

Everything an experiment produces, in one folder.

| Path | Content | In git? |
|---|---|---|
| `data/` | `audit.json` (duplicates/leakage in the raw sets), `clean_report.json` (what the clean tables keep) | yes |
| `efficiency/` | parameters, active parameters, latency per config | yes |
| `gpu_timing.json`, `summary_<tag>.md`, `ci_<tag>.json` | timing probe, mean ± sd tables, bootstrap CIs (small, final evidence) | yes |
| `runs/<run_name>/` | checkpoints (`*.pt`), per-sample predictions, logs, plots | no (store) |

Make the small files with `src/gpu_preflight.py`, `src/summarize_runs.py`, `src/bootstrap_ci.py`
and `src/measure_efficiency.py` once a run is final. Heavy outputs live in `results/runs/`
(or `$MOEDDI_RUNS_DIR`) and on the store, never in git.
