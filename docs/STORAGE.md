# Where things live

The laptop keeps **code and reference documents only**. Data, weights and run outputs live on
a store (the RDS project share now, Hugging Face later) and are fetched when needed.
Three top-level places matter:

| Folder | Holds | In git? |
|---|---|---|
| `src/ scripts/ tests/ notebooks/ docs/` | code (configs are inside it, `src/moeddi/configs/`, incl. `splits/` manifests), docs | yes |
| `results/` | small evidence: audits, efficiency, summaries (`results/*.md|json`, `data/`, `efficiency/`) | yes |
| `results/runs/` | checkpoints, per-sample predictions, logs | no, store |
| `data/` | `raw/`, `standard/`, `standard_pack/` as loose files (only `data/README.md` is tracked); RDS keeps the same content as a few archives, see "What RDS holds" | no, store |
| `Reference/` | baseline code (`tddi-main`, `BiSHop-main`, `BB2`), `paper/` (poster, showcase, workshop paper, submission; stale FDA-DDI-92 numbers), `skills/` | no, this machine only |

## Pointing the code at another disk

```bash
export MOEDDI_DATA_DIR=/Volumes/<share>/MoE_DDI/data         # replaces ./data
export MOEDDI_RUNS_DIR=/Volumes/<share>/MoE_DDI/runs         # replaces ./results/runs
```

Every script and module honours both (`moeddi/core/storage.py`, `moeddi/core/config.py`,
`scripts/run_matrix.sh`, `scripts/prepare_data.sh`). Unset = folders inside the checkout.
Training itself needs only the 29 MB pack (`bash scripts/pack_standard.sh`), not the raw CSVs.

## Hugging Face first, the laptop only for the rest

Whatever Hugging Face already holds is fetched onto the store, not uploaded from the laptop:

| Item | Source of truth | How it reaches the store |
|---|---|---|
| `raw/DDI2025`, `raw/DeepDDI`, `raw/FDA_DDI_92` | `Dataset.zip` in the HF repo | `python -m moeddi.build.hf_fetch --dest <store>/data --go` (SHA-256 of the zip and CRC32 of every file are checked) |
| Paper checkpoints and logs (original splits) | HF repo | not copied; not used for new runs |
| `raw/DDIMDL`, `raw/DDInter2`, `raw/TWOSIDES`, `standard/`, `standard_pack/` | this laptop | uploaded once as archives (2026-12-24, see "What RDS holds"); not by `sync_store.sh push data`, which would add loose copies next to them |
| New run outputs and weights | the machine that trained them | `sync_store.sh push runs|weights --go` |

On the DGX nothing is copied by hand. Two cells of <https://github.com/tommyngx/toolkitdata> (folder `train/moeddi/`) do it:
`setup.py` on the CPU machine copies the 29 MB pack from RDS to scratch, checks its SHA-256, unpacks it, updates this
code, runs the leak check and brings finished runs back after a wipe (more only when asked: `EXTRAS=`, e.g. the raw sets);
`run_gpu.py` on the GPU machine times the configs, runs `scripts/run_matrix.sh` and copies history, logs and weights to RDS
every 5 to 10 epochs (see "AIDD on RDS"). `step1_hf_to_rds.py` streams the Hugging Face zip onto RDS (no Mac needed).

`sync_store.sh push data` already skips the three HF-held raw sets (set `INCLUDE_HF_COPIES=1` to
override). `hf_fetch.py` and `sync_store.sh` both print a plan and change nothing without `--go`.

## AIDD on RDS: one project folder (from 2026-12-25)

`<RDS project share>/Research/AIDD/` holds everything of the project (before it, the data sat in `Research/MoE_DDI_data/data/`;
`toolkitdata/train/moeddi/step0_init_aidd.py` renamed that folder, nothing was copied):

| Folder | Holds |
|---|---|
| `data/` | the datasets, one archive each (table below) |
| `code/MoE_DDI/` | `MoE_DDI_<commit>.tar.gz` of every job: the exact code of a run (GitHub stays the source) |
| `runs/MoE_DDI/<run>/` | config and history (`info_*/`), summary, plots, `test_predictions.npz`, `SYNC.json`; `DONE` = final, never replaced |
| `models/MoE_DDI/<run>/` | `best_<tag>.pt` + `.sha256`: T-DDI of every seed (the other models start from it) and seed 2026 of the others |
| `logs/MoE_DDI/` | matrix log of each job and its GPU preflight report |

`run_gpu.py` writes `runs/`, `models/`, `logs/`, `code/` from the DGX over SFTP (every 5 to 10 epochs while training, then at the end of
each run); the Mac only reads them. `sync_store.sh` is for `data/` only (`STORE=<RDS share>/Research/AIDD`); its `runs` and `weights`
kinds are not used any more. The engine saves only the best checkpoint (no `last.pt`), so a stopped run starts again and finished
runs are skipped.

## What RDS holds in `AIDD/data/`

One archive per dataset, so a copy to or from the store is a handful of files, not hundreds
(the loose `standard/`, `raw/DDIMDL/`, `raw/DDInter2/` folders and the 23-piece TWOSIDES split were
removed on 2026-12-24 after their archives were verified):

| File on RDS | Size | Contents | Unpack (run from `data/`) |
|---|---|---|---|
| `raw/TWOSIDES/TWOSIDES.csv.gz` | 738 MB | TWOSIDES, one gzip file (SHA-256 pinned in `toolkitdata/train/moeddi/step1b_twosides_to_rds.py`) | use as is |
| `raw/TWOSIDES/curl.log` | 3 KB | log of the original download | none |
| `raw/DDIMDL.tar.gz` | 11 MB | DDIMDL repo + data (37 files, root folder `DDIMDL/`) | `tar -xzf raw/DDIMDL.tar.gz -C raw` |
| `raw/DDInter2.tar.gz` | 1.6 MB | DDInter2 (8 files, root folder `DDInter2/`) | `tar -xzf raw/DDInter2.tar.gz -C raw` |
| `raw/EXTERNAL_README.md`, `raw/EXTERNAL_SHA256.txt` | 2 KB | notes and checksums of the three external sets | none |
| `standard_pack/moeddi_standard.tar.gz` | 30 MB | the leak-free training set (18 files: descriptors, `clean/` tables and variants, label vocabularies) | `tar -xzf standard_pack/moeddi_standard.tar.gz -C standard` |
| `standard_pack/moeddi_standard_extra.tar.gz` | 39 MB | the 5 loose `standard/` files the pack leaves out: 3 pre-clean `pairs_*.parquet` and 2 `clean/*_train_stats.npz` (not needed for training) | `tar -xzf standard_pack/moeddi_standard_extra.tar.gz -C standard` |
| `standard_pack/moeddi_code.tar.gz` | 0.2 MB | code snapshot; older than `main`, do not rely on it | none |
| `standard_pack/moeddi_pack.sha256` | 0.2 KB | SHA-256 of `moeddi_standard.tar.gz` and `moeddi_code.tar.gz`, checked by `setup.py` / `step2_get_on_dgx.py` | none |
| `SHA256SUMS.txt` | 1 KB | one line per file above (10 files) | none |

Check the whole store with `bash scripts/sync_store.sh verify data` (about a minute).

Not on RDS yet: `raw/DDI2025`, `raw/DeepDDI`, `raw/FDA_DDI_92`. They exist only on Hugging Face
(`Dataset.zip`); run `toolkitdata/train/moeddi/step1_hf_to_rds.py` on the DGX (or `setup.py EXTRAS=hf_to_rds`) to add that zip to the store.
No weights or run outputs are stored yet: nothing has been trained on a GPU. They go to `AIDD/runs` and `AIDD/models`.

Writing to RDS from the Mac: the share is mounted twice. `/Volumes/research-data` is read-only; write
through `/Volumes/<project share>`. A single file bigger than about 36 MB failed there with
`Errno 9 Bad file descriptor` (`cp`, `rsync`, Finder). Upload big files with the resumable `.part` copy
(or SFTP from `toolkitdata`), and confirm each file by re-hashing it through the other mount.
One upload job at a time.

## Moving files to the store, with checksums

`scripts/sync_store.sh` (dry run unless `--go`; never deletes; refuses any path containing
"sculptor"):

```bash
export STORE=/Volumes/<share>/Research/AIDD                   # data/ inside it holds SHA256SUMS.txt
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
model repo for checkpoints). `huggingface-cli upload` can use the manifests above; nothing new is
uploaded to HF yet.
