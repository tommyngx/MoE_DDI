"""Standardise the three core DDI datasets into one schema and audit duplicates.

Reads only the metadata columns of ``data/raw/<dataset>/{train,validation,test}_extracted.csv``
(never the descriptor columns) and writes to ``data/standard/``:

* ``pairs_<dataset>.parquet``: one row per original pair, with an unordered
  ``pair_key`` and a cross-dataset ``pair_ik`` built from InChIKey first blocks.
* ``drugs.parquet``: one row per (dataset, source drug id) with canonical SMILES.
* ``label_vocab_<dataset>.json``: raw class id -> contiguous index.
* ``audit.json``: duplicate / leakage counts within and across datasets.

The raw data is never modified. Labels are NOT merged across datasets because
their label spaces differ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moeddi.core.storage import data_dir, standard_dir

SPLITS = ("train", "validation", "test")
META_COLUMNS = [
    "drugid-drug_a",
    "drugid-drug_b",
    "drugname-drug_a",
    "drugname-drug_b",
    "drugsmiles-drug_a",
    "drugsmiles-drug_b",
    "class",
]
DATASETS = {"DDI2025": "DDI2025", "DeepDDI_86": "DeepDDI", "FDA_DDI_92": "FDA_DDI_92"}


def unordered_key(a: pd.Series, b: pd.Series) -> pd.Series:
    """Order-independent key for a drug pair."""
    a = a.astype(str)
    b = b.astype(str)
    return pd.Series(np.where(a <= b, a + "|" + b, b + "|" + a), index=a.index)


def read_dataset(raw_root: Path, folder: str) -> pd.DataFrame:
    """Read only the metadata columns of all three splits of one dataset."""
    frames = []
    for split in SPLITS:
        path = raw_root / folder / f"{split}_extracted.csv"
        frame = pd.read_csv(path, usecols=META_COLUMNS, dtype=str)
        frame["split"] = split
        frames.append(frame)
    pairs = pd.concat(frames, ignore_index=True)
    pairs = pairs.rename(
        columns={
            "drugid-drug_a": "id_a",
            "drugid-drug_b": "id_b",
            "drugname-drug_a": "name_a",
            "drugname-drug_b": "name_b",
            "drugsmiles-drug_a": "smiles_a",
            "drugsmiles-drug_b": "smiles_b",
            "class": "label_raw",
        }
    )
    pairs["pair_key"] = unordered_key(pairs["id_a"], pairs["id_b"])
    return pairs


def inchikey_block(smiles: str) -> str | None:
    """First InChIKey block of the largest fragment, or None if unparsable."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fragments = Chem.GetMolFrags(mol, asMols=True)
    mol = max(fragments, key=lambda m: m.GetNumHeavyAtoms())
    key = inchi.MolToInchiKey(mol)
    return key.split("-")[0] if key else None


def build_drug_table(pairs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Unique source drugs of one dataset with a structure-based key."""
    left = pairs[["id_a", "name_a", "smiles_a"]].set_axis(["id", "name", "smiles"], axis=1)
    right = pairs[["id_b", "name_b", "smiles_b"]].set_axis(["id", "name", "smiles"], axis=1)
    drugs = pd.concat([left, right]).drop_duplicates("id").reset_index(drop=True)
    drugs["inchikey14"] = [inchikey_block(s) for s in drugs["smiles"]]
    drugs.insert(0, "dataset", dataset)
    return drugs


def within_dataset_audit(pairs: pd.DataFrame) -> dict:
    """Duplicate and leakage counts inside one dataset."""
    ordered = pairs["id_a"] + ">" + pairs["id_b"]
    n = len(pairs)
    exact = int(pairs.duplicated(["id_a", "id_b", "label_raw"]).sum())
    labels_per_ordered = pairs.groupby(ordered)["label_raw"].nunique()
    both_orders = pairs.assign(ordered=ordered).groupby("pair_key")["ordered"].nunique()
    reversed_keys = both_orders[both_orders > 1].index
    reversed_rows = pairs[pairs["pair_key"].isin(reversed_keys)]
    labels_per_pair = reversed_rows.groupby("pair_key")["label_raw"].nunique()
    splits_per_pair = pairs.groupby("pair_key")["split"].nunique()
    train_keys = set(pairs.loc[pairs["split"] == "train", "pair_key"])
    out = {
        "rows": n,
        "unique_ordered_pairs": int(ordered.nunique()),
        "unique_unordered_pairs": int(pairs["pair_key"].nunique()),
        "exact_duplicate_rows": exact,
        "ordered_pairs_with_conflicting_labels": int((labels_per_ordered > 1).sum()),
        "unordered_pairs_in_both_orders": int(len(reversed_keys)),
        "both_orders_with_different_labels": int((labels_per_pair > 1).sum()),
        "unordered_pairs_in_several_splits": int((splits_per_pair > 1).sum()),
        "self_pairs": int((pairs["id_a"] == pairs["id_b"]).sum()),
        "rows_missing_smiles": int((pairs["smiles_a"].isna() | pairs["smiles_b"].isna()).sum()),
    }
    for split in ("validation", "test"):
        rows = pairs[pairs["split"] == split]
        hit = int(rows["pair_key"].isin(train_keys).sum())
        out[f"{split}_rows_whose_pair_is_in_train"] = hit
        out[f"{split}_fraction_in_train"] = hit / max(len(rows), 1)
    return out


def cross_dataset_audit(tables: dict[str, pd.DataFrame]) -> dict:
    """Pair and drug overlap between datasets, using structure-based keys."""
    out: dict = {}
    names = list(tables)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            a, b = tables[first], tables[second]
            drugs_a = set(a["ik_a"].dropna()) | set(a["ik_b"].dropna())
            drugs_b = set(b["ik_a"].dropna()) | set(b["ik_b"].dropna())
            keys_a = set(a["pair_ik"].dropna())
            keys_b = set(b["pair_ik"].dropna())
            shared = keys_a & keys_b
            entry = {
                "shared_drugs": len(drugs_a & drugs_b),
                "drugs": {first: len(drugs_a), second: len(drugs_b)},
                "shared_unordered_pairs": len(shared),
                "pairs": {first: len(keys_a), second: len(keys_b)},
                "fraction_of_first_pairs_in_second": len(shared) / max(len(keys_a), 1),
                "fraction_of_second_pairs_in_first": len(shared) / max(len(keys_b), 1),
            }
            for split in ("test",):
                first_test = set(a.loc[a["split"] == split, "pair_ik"].dropna())
                second_train = set(b.loc[b["split"] == "train", "pair_ik"].dropna())
                entry[f"{first}_test_pairs_seen_in_{second}_train"] = len(first_test & second_train)
                second_test = set(b.loc[b["split"] == split, "pair_ik"].dropna())
                first_train = set(a.loc[a["split"] == "train", "pair_ik"].dropna())
                entry[f"{second}_test_pairs_seen_in_{first}_train"] = len(second_test & first_train)
            out[f"{first} vs {second}"] = entry
    return out


def add_structure_keys(pairs: pd.DataFrame, drugs: pd.DataFrame) -> pd.DataFrame:
    """Attach InChIKey blocks to each pair and an order-independent structural pair key."""
    lookup = drugs.set_index("id")["inchikey14"]
    pairs = pairs.copy()
    pairs["ik_a"] = pairs["id_a"].map(lookup)
    pairs["ik_b"] = pairs["id_b"].map(lookup)
    valid = pairs["ik_a"].notna() & pairs["ik_b"].notna()
    keys = unordered_key(pairs["ik_a"].fillna(""), pairs["ik_b"].fillna(""))
    pairs["pair_ik"] = keys.where(valid)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=data_dir() / "raw", type=Path)
    parser.add_argument("--out", default=standard_dir(), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tables: dict[str, pd.DataFrame] = {}
    drug_tables = []
    audit: dict = {"within": {}}
    for name, folder in DATASETS.items():
        pairs = read_dataset(args.raw, folder)
        drugs = build_drug_table(pairs, name)
        pairs = add_structure_keys(pairs, drugs)
        raw_labels = sorted(pairs["label_raw"].unique(), key=float)
        vocab = {raw: index for index, raw in enumerate(raw_labels)}
        pairs["label"] = pairs["label_raw"].map(vocab).astype("int32")
        pairs.insert(0, "dataset", name)
        pairs.to_parquet(args.out / f"pairs_{name}.parquet", index=False)
        (args.out / f"label_vocab_{name}.json").write_text(json.dumps(vocab, indent=1))
        audit["within"][name] = within_dataset_audit(pairs)
        audit["within"][name]["classes"] = len(vocab)
        audit["within"][name]["drugs"] = len(drugs)
        audit["within"][name]["drugs_without_structure_key"] = int(drugs["inchikey14"].isna().sum())
        tables[name] = pairs
        drug_tables.append(drugs)
        print(name, audit["within"][name], flush=True)
    pd.concat(drug_tables, ignore_index=True).to_parquet(args.out / "drugs.parquet", index=False)
    audit["across"] = cross_dataset_audit(tables)
    (args.out / "audit.json").write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit["across"], indent=1))


if __name__ == "__main__":
    main()
