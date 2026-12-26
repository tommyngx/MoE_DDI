"""What an explanation may say: the model's prediction for a pair and what the model used.

One record per test pair holds the two drug names, the predicted interaction as a sentence,
its probability, the next most likely interactions and, for a routed model, the descriptor
families the router gave weight to. Nothing else goes into a prompt, so a text can be
checked against its record (`score.py`).

The sentences of the 178 interaction types (`ddi2025_types.csv`) come from the T-DDI release
(`material/converted_ddi_types_grouped.csv`, Apache-2.0); `code` is the label of the clean
DDI2025 table (`label_raw`). Only DDI2025 has such a table, so only DDI2025 can be explained.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

TYPES_FILE = Path(__file__).with_name("ddi2025_types.csv")

# What each descriptor family measures (RDKit / PyBioMed MOE-type descriptors). The second
# item is how a text may name the family without its code name (used by score.py).
FAMILIES = {
    "PEOE_VSA": ("surface area split by partial atomic charge", ("partial charge",)),
    "SlogP_VSA": ("surface area split by lipophilicity", ("lipophil",)),
    "MR_VSA": ("surface area split by molar refractivity", ("refractivity",)),
    "EState_VSA": (
        "surface area split by electrotopological state",
        ("surface area split by electrotopological",),
    ),
    "VSA_EState": (
        "electrotopological state summed over bins of surface area",
        ("electrotopological state summed",),
    ),
    "LabuteASA": ("approximate total surface area of the molecule", ("total surface area",)),
    "MTPSA": ("polar surface area", ("polar surface",)),
}


def load_types(path: Path = TYPES_FILE) -> dict[int, dict]:
    """label code -> {sentence, event_type, group}."""
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            int(row["code"]): {
                "sentence": row["sentence"],
                "event_type": row["event_type"],
                "group": row["group"],
            }
            for row in csv.DictReader(handle)
        }


def fill(sentence: str, drug_a: str, drug_b: str) -> str:
    return sentence.replace("drug_a", drug_a).replace("drug_b", drug_b)


def support_group(train_rows: int, few: int = 20, many: int = 100) -> str:
    return "tail" if train_rows < few else "head" if train_rows > many else "medium"


def choose_rows(
    rows: np.ndarray, groups: np.ndarray, count: int, seed: int
) -> np.ndarray:
    """`count` test rows, a third from each of head / medium / tail (by the true class) as
    far as a group has rows; what a small group cannot give is taken from the others."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    pools = {name: rng.permutation(rows[groups == name]) for name in ("tail", "medium", "head")}
    share = count // 3
    for name in ("tail", "medium", "head"):
        chosen.extend(pools[name][:share].tolist())
        pools[name] = pools[name][share:]
    rest = np.concatenate([pools["head"], pools["medium"], pools["tail"]])
    chosen.extend(rest[: max(0, count - len(chosen))].tolist())
    return np.sort(np.asarray(chosen[:count], dtype=np.int64))


def build_records(
    config: dict,
    checkpoint: str | Path,
    *,
    count: int = 200,
    seed: int = 0,
    device: torch.device | str = "cpu",
    top_families: int = 3,
) -> list[dict]:
    """Records for `count` test pairs of the config's clean DDI2025 table."""
    import pandas as pd

    from moeddi.core.config import resolve_stats_path
    from moeddi.data.clean_data import clean_root, source_from_config
    from moeddi.data.preprocessing import TrainStatistics
    from moeddi.models.networks import build_model
    from moeddi.training.engine import _forward, load_and_validate_schema

    data = config["data"]
    if data.get("clean_dataset") != "DDI2025":
        raise ValueError("explanations need the DDI2025 clean table (it has the type sentences)")
    std = clean_root(config)
    types = load_types()
    vocabulary = json.loads((std / "label_vocab_DDI2025.json").read_text())
    code_of_label = {int(index): int(code) for code, index in vocabulary.items()}

    schema = load_and_validate_schema(config)
    statistics = TrainStatistics.load(resolve_stats_path(config), schema)
    source = source_from_config(config)
    # class index of the model -> label code of the table -> sentence
    codes = [code_of_label[int(label)] for label in statistics.label_values]
    missing = [code for code in codes if code not in types]
    if missing:
        raise ValueError(f"no sentence for label codes {missing[:5]}")
    train_rows = np.asarray(statistics.class_counts)

    device = torch.device(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["schema_fingerprint"] != schema.fingerprint:
        raise ValueError("Checkpoint schema does not match the dataset")
    model = build_model(config, schema).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    family_names = list(getattr(model, "family_names", ()))

    test_rows = source.rows("test")
    true_class = np.searchsorted(statistics.label_values, source.labels[test_rows])
    groups = np.array([support_group(int(train_rows[c])) for c in true_class])
    rows = choose_rows(test_rows, groups, count, seed)
    names = pd.read_parquet(
        std / "clean" / "pairs_DDI2025.parquet", columns=["name_a", "name_b"]
    ).iloc[rows]
    normalization = config["preprocessing"].get("normalization", "standardize")

    probabilities, routing = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 256):
            part = rows[start : start + 256]
            features = statistics.transform(source.features(part), normalization)
            output = _forward(model, torch.from_numpy(features).to(device))
            probabilities.append(torch.softmax(output.logits.float(), dim=-1).cpu().numpy())
            routing.append(output.router_probabilities.float().cpu().numpy())
    probabilities = np.concatenate(probabilities)
    routing = np.concatenate(routing)

    def described(position: int, index: int, drug_a: str, drug_b: str) -> dict:
        entry = types[codes[index]]
        return {
            "code": codes[index],
            "text": fill(entry["sentence"], drug_a, drug_b),
            "event_type": entry["event_type"],
            "group": entry["group"],
            "probability": round(float(probabilities[position, index]), 4),
        }

    records = []
    for position, row in enumerate(rows):
        drug_a, drug_b = str(names.iloc[position, 0]), str(names.iloc[position, 1])
        order = np.argsort(probabilities[position])[::-1][:3]
        truth = int(np.searchsorted(statistics.label_values, source.labels[row]))
        families = []
        if routing.shape[1] == len(family_names) and family_names:
            weights = routing[position]
            for index in np.argsort(weights)[::-1][:top_families]:
                if weights[index] > 0.005:
                    name = family_names[index]
                    families.append({
                        "name": name,
                        "weight": round(float(weights[index]), 4),
                        "note": FAMILIES.get(name, ("a group of descriptors", ()))[0],
                    })
        records.append({
            "row": int(row),
            "drug_a": drug_a,
            "drug_b": drug_b,
            "predicted": described(position, int(order[0]), drug_a, drug_b),
            "alternatives": [
                described(position, int(index), drug_a, drug_b) for index in order[1:]
            ],
            "true": {"code": codes[truth], "text": fill(types[codes[truth]]["sentence"],
                                                         drug_a, drug_b)},
            "correct": bool(order[0] == truth),
            "support_group": support_group(int(train_rows[truth])),
            "families": families,
        })
    return records
