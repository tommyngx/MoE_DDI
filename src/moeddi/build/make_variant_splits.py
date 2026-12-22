"""Unseen-drug evaluation splits over the clean tables.

Drugs (by structure key) are held out, never pairs, so a test drug has no row in train:
  unseen_drug_one   test = pairs with >=1 test drug   (the other drug may be known)
  unseen_drug_both  test = pairs where both drugs are test drugs (hardest, smaller)
Validation is built the same way from a disjoint set of validation drugs. Pairs that mix a
test drug with a validation drug are excluded. Rows whose label never occurs in train are
dropped from validation/test (the model cannot be asked about a class it never saw).
Output: data/standard/clean/variants/<dataset>_<variant>_s<seed>.npy, one entry per row of
the clean table: "train" | "validation" | "test" | "" (excluded).

Run:  python -m moeddi.build.make_variant_splits [--std data/standard]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moeddi.core.storage import standard_dir

VARIANTS = {"unseen_drug_one": (0.10, 0.10), "unseen_drug_both": (0.20, 0.10)}


def unseen_drug_split(pairs: pd.DataFrame, variant: str, seed: int) -> np.ndarray:
    test_frac, val_frac = VARIANTS[variant]
    key_a = pairs["ik_a"].fillna("id:" + pairs["id_a"]).to_numpy()
    key_b = pairs["ik_b"].fillna("id:" + pairs["id_b"]).to_numpy()
    drugs = np.unique(np.concatenate([key_a, key_b]))
    rng = np.random.default_rng(seed)
    rng.shuffle(drugs)
    n_test, n_val = round(len(drugs) * test_frac), round(len(drugs) * val_frac)
    test_drugs, val_drugs = set(drugs[:n_test]), set(drugs[n_test : n_test + n_val])
    a_test = np.fromiter((d in test_drugs for d in key_a), bool, len(key_a))
    b_test = np.fromiter((d in test_drugs for d in key_b), bool, len(key_b))
    a_val = np.fromiter((d in val_drugs for d in key_a), bool, len(key_a))
    b_val = np.fromiter((d in val_drugs for d in key_b), bool, len(key_b))
    any_test, any_val = a_test | b_test, a_val | b_val
    both = variant.endswith("both")
    test_rows = (a_test & b_test) if both else any_test
    val_rows = (a_val & b_val) if both else any_val
    out = np.full(len(pairs), "", dtype=object)
    out[~any_test & ~any_val] = "train"
    out[test_rows & ~any_val] = "test"
    out[val_rows & ~any_test] = "validation"
    seen = set(pairs.loc[out == "train", "label"])
    unseen = ~pairs["label"].isin(seen).to_numpy()
    out[unseen & (out != "train")] = ""
    return out.astype("U10")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--std", default=standard_dir(), type=Path)
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    out_dir = args.std / "clean" / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for table in sorted((args.std / "clean").glob("pairs_*.parquet")):
        dataset = table.stem.removeprefix("pairs_")
        pairs = pd.read_parquet(table, columns=["id_a", "id_b", "ik_a", "ik_b", "label"])
        for variant in VARIANTS:
            split = unseen_drug_split(pairs, variant, args.seed)
            name = f"{variant}_s{args.seed}"
            np.save(out_dir / f"{dataset}_{name}.npy", split)
            counts = {r: int((split == r).sum()) for r in ("train", "validation", "test")}
            report[f"{dataset}/{name}"] = {**counts, "excluded": int((split == "").sum())}
    (out_dir / "variants_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
