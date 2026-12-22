import numpy as np
import pandas as pd

from moeddi.build.make_standard_splits import add_group, build_clean, check_clean, dedupe_pair_label


def _raw(rows, name):
    frame = pd.DataFrame(rows, columns=["id_a", "id_b", "label", "split"])
    ends = zip(frame.id_a, frame.id_b, strict=True)
    frame["pair_key"] = [f"{min(a, b)}|{max(a, b)}" for a, b in ends]
    for col in ("name", "smiles"):
        frame[f"{col}_a"] = "x"
        frame[f"{col}_b"] = "y"
    frame["ik_a"] = frame["id_a"]
    frame["ik_b"] = frame["id_b"]
    frame["pair_ik"] = frame["pair_key"]
    frame["dataset"] = name
    return frame


def test_dedupe_keeps_one_row_per_pair_and_label():
    rows = [("A", "B", 1, "train")] * 3 + [("B", "A", 1, "test"), ("A", "B", 2, "train")]
    out = dedupe_pair_label(add_group(_raw(rows, "d")))
    assert len(out) == 2
    assert set(out["n_labels_for_pair"]) == {2}
    assert (out["id_a"] <= out["id_b"]).all()


def test_clean_tables_have_no_leak_within_or_across():
    rng = np.random.default_rng(0)
    ids = [f"D{i}" for i in range(60)]
    rows = []
    for _ in range(600):
        a, b = rng.choice(ids, 2, replace=False)
        rows.append((a, b, int(rng.integers(0, 3)), rng.choice(["train", "validation", "test"])))
    first = _raw(rows, "DDI2025")
    # second dataset: same pairs in another random split plus duplicates and a self pair
    rows2 = [(a, b, label, rng.choice(["train", "validation", "test"])) for a, b, label, _ in rows]
    rows2 += rows2[:100] + [("D1", "D1", 0, "train")]
    second = _raw(rows2, "DeepDDI_86")
    clean, report = build_clean({"DDI2025": first, "DeepDDI_86": second})
    result = check_clean(clean)
    assert result["ok"], result
    assert report["DeepDDI_86"]["self_pairs_dropped"] == 1
    assert report["DeepDDI_86"]["pairs_inherited_split_from_earlier_dataset"] > 0
