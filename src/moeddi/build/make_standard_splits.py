"""Build the clean, leak-free pair tables from the standardised raw tables.

Input : data/standard/pairs_<dataset>.parquet   (made by standardize.py)
Output: data/standard/clean/pairs_<dataset>.parquet, clean_report.json

Rules applied, in order:
1. Drop self pairs (both drugs share one structure key).
2. A pair is identified by its structural key `pair_ik` (order independent, merges
   brand-name aliases of one molecule); the drug-id key is the fallback.
3. Keep one row per (pair, label). A pair with several labels stays, as several rows,
   and carries `n_labels_for_pair` so evaluation can treat it separately.
4. The split is decided per pair, never per row, so no pair is in two splits.
5. Rows whose label never occurs in train are dropped (cannot be learned or fairly tested).
6. Datasets are processed in PRIORITY order. A pair already placed by an earlier
   dataset keeps that split in later ones, so a pair that is test in one dataset
   is never train in another (no leak when one dataset is used to validate another).
7. DDI2025 keeps its published split (only structural duplicates removed). The other datasets get a
   60/20/20 split stratified by label, seeded and deterministic.

Run:  python -m moeddi.build.make_standard_splits [--std data/standard]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moeddi.core.storage import standard_dir

PRIORITY = ("DDI2025", "DeepDDI_86", "FDA_DDI_92")
KEEP_ORIGINAL_SPLIT = {"DDI2025"}
FRACTIONS = (0.6, 0.2, 0.2)
SPLITS = ("train", "validation", "test")
SEED = 2026


def add_group(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add `group`: structural pair key when known, else drug-id pair key."""
    pairs = pairs.copy()
    pairs["group"] = pairs["pair_ik"].where(pairs["pair_ik"].notna(), "id:" + pairs["pair_key"])
    return pairs


def drop_self_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    same_structure = pairs["ik_a"].notna() & (pairs["ik_a"] == pairs["ik_b"])
    return pairs[(pairs["id_a"] != pairs["id_b"]) & ~same_structure]


def dedupe_pair_label(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, label); ids/names put in a fixed order inside each row."""
    pairs = pairs.sort_values(["group", "label"], kind="stable")
    pairs = pairs.drop_duplicates(["group", "label"], keep="first").copy()
    swap = pairs["id_a"].astype(str) > pairs["id_b"].astype(str)
    for left, right in (("id", "id"), ("name", "name"), ("smiles", "smiles"), ("ik", "ik")):
        a, b = f"{left}_a", f"{right}_b"
        pairs.loc[swap, [a, b]] = pairs.loc[swap, [b, a]].to_numpy()
    pairs["n_labels_for_pair"] = pairs.groupby("group")["label"].transform("size").astype("int16")
    return pairs.reset_index(drop=True)


def stratified_group_split(
    groups: pd.DataFrame, rng: np.random.Generator, fractions=FRACTIONS
) -> pd.Series:
    """Assign each group (columns: group, label) to a split, stratified by its rarest label.

    `label` must already be the group's stratification label. Classes with fewer than
    three groups go to train so evaluation never sees a class the model could not train on.
    """
    assignment = pd.Series(index=groups["group"], dtype=object)
    for _, members in groups.groupby("label"):
        names = members["group"].to_numpy()
        rng.shuffle(names)
        n = len(names)
        if n < 3:
            assignment.loc[names] = "train"
            continue
        n_val = max(1, round(n * fractions[1]))
        n_test = max(1, round(n * fractions[2]))
        assignment.loc[names[:n_test]] = "test"
        assignment.loc[names[n_test : n_test + n_val]] = "validation"
        assignment.loc[names[n_test + n_val :]] = "train"
    return assignment


def build_clean(raw: dict[str, pd.DataFrame], seed: int = SEED) -> tuple[dict, dict]:
    """Return clean tables per dataset and a report of what was removed or inherited."""
    rng = np.random.default_rng(seed)
    placed: dict[str, str] = {}  # group -> split fixed by an earlier dataset
    clean: dict[str, pd.DataFrame] = {}
    report: dict = {}
    for name in PRIORITY:
        if name not in raw:
            continue
        pairs = add_group(raw[name])
        rows_in = len(pairs)
        pairs = drop_self_pairs(pairs)
        rows_no_self = len(pairs)
        orig_split = pairs.groupby("group")["split"].first()
        pairs = dedupe_pair_label(pairs)
        pairs["orig_split"] = pairs["group"].map(orig_split)
        group_label_count = pairs["label"].value_counts()
        group_frame = (
            pairs.assign(rank=pairs["label"].map(group_label_count))
            .sort_values(["group", "rank"], kind="stable")
            .drop_duplicates("group")[["group", "label"]]
        )
        if name in KEEP_ORIGINAL_SPLIT:
            fresh = orig_split.copy()
            fresh = fresh[~fresh.index.isin(placed)]
            decided = fresh.to_dict()
        else:
            free = group_frame[~group_frame["group"].isin(placed)]
            decided = stratified_group_split(free, rng).to_dict()
        inherited = int(group_frame["group"].isin(placed).sum())
        mapping = {**decided, **{g: placed[g] for g in group_frame["group"] if g in placed}}
        pairs["split"] = pairs["group"].map(mapping)
        placed.update({g: s for g, s in mapping.items() if g not in placed})
        pairs["dataset"] = name
        in_train = set(pairs.loc[pairs["split"] == "train", "label"])
        unseen = ~pairs["label"].isin(in_train)
        pairs = pairs[~unseen].reset_index(drop=True)
        clean[name] = pairs
        report[name] = {
            "rows_in": rows_in,
            "self_pairs_dropped": rows_in - rows_no_self,
            "rows_out": len(pairs),
            "unique_pairs": int(pairs["group"].nunique()),
            "pairs_with_several_labels": int((pairs.groupby("group").size() > 1).sum()),
            "pairs_inherited_split_from_earlier_dataset": inherited,
            "rows_per_split": pairs["split"].value_counts().to_dict(),
            "classes": int(pairs["label"].nunique()),
            "rows_dropped_label_absent_from_train": int(unseen.sum()),
        }
    return clean, report


def check_clean(clean: dict[str, pd.DataFrame]) -> dict:
    """Leak checks. Every count must be 0 for the tables to be accepted."""
    result: dict = {"within": {}, "across": {}}
    for name, table in clean.items():
        per_group = table.groupby("group")["split"].nunique()
        dup = int(table.duplicated(["group", "label"]).sum())
        result["within"][name] = {
            "pairs_in_more_than_one_split": int((per_group > 1).sum()),
            "duplicate_pair_label_rows": dup,
            "self_pairs": int((table["id_a"] == table["id_b"]).sum()),
            "unknown_split_rows": int((~table["split"].isin(SPLITS)).sum()),
        }
    names = list(clean)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            a = clean[first].groupby("group")["split"].first()
            b = clean[second].groupby("group")["split"].first()
            shared = a.index.intersection(b.index)
            result["across"][f"{first}__{second}"] = {
                "shared_pairs": int(len(shared)),
                "shared_pairs_with_different_split": int((a[shared] != b[shared]).sum()),
            }
    result["ok"] = all(
        value == 0 for block in result["within"].values() for value in block.values()
    ) and all(
        block["shared_pairs_with_different_split"] == 0 for block in result["across"].values()
    )
    return result


def load_raw(std: Path) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(std / f"pairs_{name}.parquet")
        for name in PRIORITY
        if (std / f"pairs_{name}.parquet").exists()
    }


def load_clean(std: Path, name: str, split: str | None = None) -> pd.DataFrame:
    """Load one clean dataset (optionally one split). Training code should use this."""
    table = pd.read_parquet(std / "clean" / f"pairs_{name}.parquet")
    return table if split is None else table[table["split"] == split].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--std", default=standard_dir(), type=Path)
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--check-only", action="store_true", help="only re-check written tables")
    args = parser.parse_args()
    out = args.std / "clean"
    if args.check_only:
        present = [n for n in PRIORITY if (out / f"pairs_{n}.parquet").exists()]
        clean = {n: load_clean(args.std, n) for n in present}
        report = {}
    else:
        clean, report = build_clean(load_raw(args.std), args.seed)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in clean.items():
            table.to_parquet(out / f"pairs_{name}.parquet", index=False)
    checks = check_clean(clean)
    if not args.check_only:
        payload = json.dumps({"build": report, "checks": checks}, indent=1)
        (out / "clean_report.json").write_text(payload)
    print(json.dumps({"build": report, "checks": checks}, indent=1, default=str))
    if not checks["ok"]:
        raise SystemExit("LEAK CHECK FAILED: see report above")


if __name__ == "__main__":
    main()
