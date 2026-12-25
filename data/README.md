# data/

All data in one place; nothing here is committed except this README.
`raw/` is the untouched source data, `standard/` the clean tables built from it,
`standard_pack/` their 29 MB archive for Colab.

Where each part comes from (details: `results/data/hf_sources.json`):
- `raw/DDI2025`, `raw/DeepDDI`, `raw/FDA_DDI_92` (+ `DATASET_README.md`) are the contents of
  `Dataset.zip` on Hugging Face (`TommyNgx/MoE_DDI`). They are fetched, not uploaded:
  `python -m moeddi.build.hf_fetch --dest <store>/data --go` downloads the zip onto the store, checks its
  SHA-256 and unpacks with a per-file CRC check.
- `raw/DDIMDL`, `raw/DDInter2`, `raw/TWOSIDES` (checksums in `raw/EXTERNAL_SHA256.txt`) and
  `standard/`, `standard_pack/` are not on Hugging Face; they were uploaded to the store once, as
  archives (one per dataset): see "What RDS holds" in `docs/STORAGE.md`.

| raw/ folder | Source | Task / labels |
|---|---|---|
| DDI2025 | main corpus (T-DDI), 3 CSVs + train_stats.npz | 178 interaction types, 3,780 descriptors |
| DeepDDI | DeepDDI repo + data | 86 interaction types |
| FDA_DDI_92 | DDI_FDA2026 | 92 interaction types |
| DDIMDL | github.com/YifanDengWHU/DDIMDL | 65 event types, DrugBank 5.1.3 |
| DDInter2 | ddinter2.scbdd.com | 3 severity levels (auxiliary only) |
| TWOSIDES | tatonettilab-resources.s3.amazonaws.com | multi-label side effects (FAERS) |

Licences have not been checked. Run the overlap check before using any set as external
validation (drug overlap summary: `results/data/drug_overlap_summary.json`).

## Clean tables (use these for training)

`bash scripts/prepare_data.sh` builds `data/standard/clean/pairs_<dataset>.parquet`
(also `clean_report.json`). Rules: self pairs and name-alias duplicates removed, one
row per (pair, label), split decided per pair, and a pair keeps the same split in every
dataset (priority DDI2025 > DeepDDI-86 > FDA-DDI-92), so no leak inside or across sets.
`bash scripts/prepare_data.sh check` re-verifies in seconds; load with
`make_standard_splits.load_clean(std, name, split)`.

| Dataset | Raw rows | Clean rows | Classes in train | Note |
|---|---|---|---|---|
| DDI2025 | 868,069 | 836,949 | 178 | main benchmark |
| DeepDDI-86 | 192,284 | 185,171 | 83-86 | 63% of its pairs are also in DDI2025 (same split in both) |
| FDA-DDI-92 | 399,021 | 12,774 | 90 | only 7,825 distinct pairs; small and noisy |

The original published splits differ, so numbers on these tables are not comparable with earlier
reported results. Full audit: `results/data/audit.json` and `clean_report.json`.

## Features (3,780 T-DDI descriptors for all three datasets)

`moeddi.build.compute_features` rebuilds the T-DDI pair features from SMILES: 60 MOE-type RDKit
descriptors per drug -> 3,780 pair columns (drug a, drug b, sums, 60x60 ordered products,
3-decimal rounding). Only the 60 numbers per drug are stored
(`data/standard/drug_descriptors.parquet`, 6,352 drugs); expand per batch with
`features_for_pairs(pairs, drug_table, recipe)`. No 19 GB CSV is needed.
Verified against the released DDI2025 CSVs: 3,000 random rows each from train, validation
and test (and the first 1,000 rows) match in all 3,780 columns (tolerance 2e-3).
Note: RDKit 2017.09 bucketed VSA_EState with the EState bin edges; the module does the same
on purpose so values match the released files. DeepDDI-86 has one drug (DB11630) with an
unparsable SMILES; its 10 pairs get NaN features and `keep=False`.

## Training from the clean tables

`python -m moeddi.training.train --config moeddi --clean DDI2025 [--clean-variant unseen_drug_one_s2026]`
(also `dump_predictions.py`; variants come from `moeddi.build.make_variant_splits`). Everything training
needs fits in one 29 MB archive: `bash scripts/pack_standard.sh` (checks for leaks first, writes
`data/standard_pack/moeddi_standard.tar.gz` and `moeddi_pack.sha256`). Experiment matrix:
`docs/EXPERIMENT_PLAN.md`; Colab runner: `notebooks/run_experiments.ipynb`.
