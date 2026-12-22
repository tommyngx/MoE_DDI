# Where things live

The laptop keeps **code and reference documents only**. Data, weights and run outputs live on
a store (the RDS project share now, Hugging Face later) and are fetched when needed.
Three top-level places matter:

| Folder | Holds | In git? |
|---|---|---|
| `src/ configs/ scripts/ tests/ notebooks/ docs/` | code, configs (incl. `configs/splits/` manifests), docs | yes |
| `results/` | small evidence: audits, efficiency, summaries (`results/*.md|json`, `data/`, `efficiency/`) | yes |
| `results/runs/` | checkpoints, per-sample predictions, logs | no, store |
| `data/` | `raw/`, `external/`, `hf_download/`, `standard/`, `standard_pack/` (only `data/README.md` is tracked) | no, store |
| `Reference/` | baseline code (`tddi-main`, `BiSHop-main`, `BB2`), `paper/` (poster, showcase, workshop paper, submission; stale FDA-DDI-92 numbers), `skills/` | no, this machine only |

## Pointing the code at another disk

```bash
export MOEDDI_DATA_DIR=/Volumes/<share>/MoE_DDI/data         # replaces ./data
export MOEDDI_RUNS_DIR=/Volumes/<share>/MoE_DDI/runs         # replaces ./results/runs
```

Every script and module honours both (`src/storage.py`, `src/config.py`,
`scripts/run_matrix.sh`, `scripts/prepare_data.sh`). Unset = folders inside the checkout.
Training itself needs only the 29 MB pack (`bash scripts/pack_standard.sh`), not the raw CSVs.

## Moving files to the store, with checksums

`scripts/sync_store.sh` (dry run unless `--go`; never deletes; refuses any path containing
"sculptor"):

```bash
export STORE=/Volumes/<share>/<project>/MoE_DDI_store
bash scripts/sync_store.sh status                 # sizes and whether the store has manifests
bash scripts/sync_store.sh push data --go         # local -> store, writes SHA256SUMS.txt
bash scripts/sync_store.sh verify data            # re-hash the store copy
bash scripts/sync_store.sh prune-plan data        # lists local files verified on the store
```

Kinds: `data`, `runs` (logs and predictions), `weights` (`*.pt`). Local files are **never
removed by the scripts**: `prune-plan` only prints what is safe to delete, and only after the
store copy verifies. Review that list, then delete (to the Trash) yourself or ask for it.

Order of operations for the laptop: push, verify, prune-plan, you approve, delete locally.

## Hugging Face later

The same `data/` and `results/runs/` layout maps to HF repos (dataset repo for the pack,
model repo for checkpoints). `huggingface-cli upload` can use the manifests above; nothing is
uploaded to HF yet.
