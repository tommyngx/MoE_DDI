"""Recompute the 3,780 T-DDI pair descriptors from SMILES, without the 19 GB CSVs.

T-DDI describes a pair (a, b) from 60 per-drug MOE-type RDKit descriptors:
    plain name   -> drug a value                         (60)
    name + "ex"  -> drug b value                         (60)
    X + X        -> a[X] + b[X]                          (60)
    X * Y        -> a[X] * b[Y], every ordered X, Y      (3,600)
Every value is rounded to 3 decimals, as in PyBioMed. So only the 60 numbers per drug are
stored (drug_descriptors.parquet) and the 3,780 columns are rebuilt per batch.

The released CSVs were made with RDKit 2017.09.3; verify_against_csv() reports how closely
the installed RDKit reproduces them before trusting the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moeddi.core.storage import ROOT, standard_dir

# RDKit is imported lazily: training only needs the stored per-drug table, not RDKit.
# The released CSVs have 11 VSA_EState columns (0..10). RDKit 2017.09 bucketed VSA_EState with
# the EState bin edges (an old library quirk); current RDKit uses its own 9 edges and gives
# 10 columns. To reproduce the released features the EState edges are passed explicitly.

BASE_NAMES = (
    ["LabuteASA", "MTPSA"]
    + [f"slogPVSA{i}" for i in range(12)]
    + [f"MRVSA{i}" for i in range(10)]
    + [f"PEOEVSA{i}" for i in range(14)]
    + [f"EstateVSA{i}" for i in range(11)]
    + [f"VSAEstate{i}" for i in range(11)]
)
BASE_INDEX = {name: i for i, name in enumerate(BASE_NAMES)}


def drug_descriptors(smiles: str) -> np.ndarray:
    """The 60 per-drug descriptors, rounded to 3 decimals; NaN row if SMILES is unparsable."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MolSurf, rdMolDescriptors
    from rdkit.Chem.EState import EState_VSA

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return np.full(len(BASE_NAMES), np.nan)
    values = [
        MolSurf.pyLabuteASA(mol, includeHs=1),
        rdMolDescriptors.CalcTPSA(mol),
        *rdMolDescriptors.SlogP_VSA_(mol),
        *rdMolDescriptors.SMR_VSA_(mol),
        *rdMolDescriptors.PEOE_VSA_(mol),
        *EState_VSA.EState_VSA_(mol),
        *EState_VSA.VSA_EState_(mol, list(EState_VSA.estateBins)),
    ]
    return np.round(np.asarray(values, dtype=np.float64), 3)


def read_feature_names(path: Path, drop: int = 6) -> list[str]:
    """T-DDI feature list file: the first `drop` lines are identity columns."""
    return [line.strip() for line in path.read_text().splitlines() if line.strip()][drop:]


def compile_recipe(names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each output column: (kind, index_x, index_y); kind 0=a, 1=b, 2=sum, 3=product."""
    kind = np.zeros(len(names), dtype=np.int8)
    ix = np.zeros(len(names), dtype=np.int16)
    iy = np.zeros(len(names), dtype=np.int16)
    for position, name in enumerate(names):
        if "*" in name:
            left, right = name.split("*")
            kind[position], ix[position], iy[position] = 3, BASE_INDEX[left], BASE_INDEX[right]
        elif "+" in name:
            left, _ = name.split("+")
            kind[position], ix[position], iy[position] = 2, BASE_INDEX[left], BASE_INDEX[left]
        elif name.endswith("ex"):
            kind[position], ix[position] = 1, BASE_INDEX[name[:-2]]
        else:
            kind[position], ix[position] = 0, BASE_INDEX[name]
    return kind, ix, iy


def pair_features(da: np.ndarray, db: np.ndarray, recipe) -> np.ndarray:
    """Expand per-drug descriptors (n, 60) of drugs a and b into (n, len(recipe)) features."""
    kind, ix, iy = recipe
    out = np.empty((len(da), len(kind)), dtype=np.float64)
    for code, formula in (
        (0, lambda: da[:, ix[kind == 0]]),
        (1, lambda: db[:, ix[kind == 1]]),
        (2, lambda: np.round(da[:, ix[kind == 2]] + db[:, ix[kind == 2]], 3)),
        (3, lambda: np.round(da[:, ix[kind == 3]] * db[:, iy[kind == 3]], 3)),
    ):
        out[:, kind == code] = formula()
    return out


def features_for_pairs(
    pairs: pd.DataFrame, drug_table: pd.DataFrame, recipe, dtype=np.float32
) -> tuple[np.ndarray, np.ndarray]:
    """Features (n, 3780) for clean pair rows (columns dataset, id_a, id_b).

    Returns (X, keep): rows whose drug has no descriptors (unparsable SMILES) are marked
    False in `keep` and must be dropped by the caller. Call per batch for big tables.
    """
    dataset = pairs["dataset"].iloc[0]
    table = drug_table[drug_table["dataset"] == dataset].set_index("id")[BASE_NAMES]
    da = table.reindex(pairs["id_a"]).to_numpy()
    db = table.reindex(pairs["id_b"]).to_numpy()
    keep = ~(np.isnan(da).any(axis=1) | np.isnan(db).any(axis=1))
    x = np.full((len(pairs), len(recipe[0])), np.nan, dtype=dtype)
    x[keep] = pair_features(da[keep], db[keep], recipe).astype(dtype)
    return x, keep


def build_drug_table(drugs: pd.DataFrame) -> pd.DataFrame:
    """One row of 60 descriptors per drug id (columns: dataset, id, smiles)."""
    rows = np.vstack([drug_descriptors(s) for s in drugs["smiles"]])
    table = pd.DataFrame(rows, columns=BASE_NAMES)
    table.insert(0, "smiles", drugs["smiles"].to_numpy())
    table.insert(0, "id", drugs["id"].to_numpy())
    table.insert(0, "dataset", drugs["dataset"].to_numpy())
    return table


def verify_against_csv(csv: Path, names_file: Path, rows: int = 300, sample: int = 0) -> dict:
    """Recompute rows of a released CSV and compare every feature column.

    sample=0 checks the first `rows` rows; sample=N checks about N random rows spread over
    the whole file (reads the file once, keeps only the sampled rows in memory).
    """
    names = read_feature_names(names_file)
    if sample:
        total = sum(1 for _ in open(csv, "rb")) - 1
        rng = np.random.default_rng(0)
        keep = set(rng.choice(total, size=min(sample, total), replace=False).tolist())
        head = pd.read_csv(csv, skiprows=lambda i: i > 0 and (i - 1) not in keep)
    else:
        head = pd.read_csv(csv, nrows=rows)
    recipe = compile_recipe(names)
    da = np.vstack([drug_descriptors(s) for s in head["drugsmiles-drug_a"]])
    db = np.vstack([drug_descriptors(s) for s in head["drugsmiles-drug_b"]])
    mine = pair_features(da, db, recipe)
    ref = head[names].to_numpy(dtype=np.float64)
    close = np.isclose(mine, ref, rtol=1e-3, atol=2e-3, equal_nan=True)
    per_column = close.mean(axis=0)
    per_row = close.all(axis=1)
    return {
        "rows": int(len(head)),
        "columns": len(names),
        "cells_matching": float(close.mean()),
        "rows_fully_matching": float(per_row.mean()),
        "columns_fully_matching": int((per_column == 1.0).sum()),
        "worst_columns": [
            (names[i], float(per_column[i])) for i in np.argsort(per_column)[:10]
        ],
        "nan_rows_mine": int(np.isnan(mine).any(axis=1).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="released train_extracted.csv to compare with")
    parser.add_argument("--names", type=Path, default=ROOT / "Reference" / "tddi-main" / "material"
                        / "list_of_all_features_ascending_order.txt")
    parser.add_argument("--std", type=Path, default=standard_dir())
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--sample", type=int, default=0, help="random rows over the whole file")
    args = parser.parse_args()
    if args.verify:
        report = verify_against_csv(args.verify, args.names, args.rows, args.sample)
        print(json.dumps(report, indent=1))
        return
    names = read_feature_names(args.names)
    (args.std / "feature_names.txt").write_text("\n".join(names) + "\n")
    drugs = pd.read_parquet(args.std / "drugs.parquet")
    table = build_drug_table(drugs)
    table.to_parquet(args.std / "drug_descriptors.parquet", index=False)
    print(len(table), "drugs;", int(table[BASE_NAMES].isna().any(axis=1).sum()), "unparsable")


if __name__ == "__main__":
    main()
