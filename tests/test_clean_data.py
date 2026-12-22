import numpy as np
import pandas as pd

from moeddi.build.compute_features import BASE_NAMES, compile_recipe
from moeddi.build.make_variant_splits import unseen_drug_split
from moeddi.data.clean_data import CleanBatchStream, CleanSource

NAMES = ["LabuteASA", "MTPSAex", "LabuteASA+LabuteASA", "LabuteASA*MTPSA"]


def _source(split):
    rng = np.random.default_rng(0)
    n = len(split)
    return CleanSource(
        dataset="D",
        labels=np.arange(n) % 3,
        split=np.asarray(split, dtype=object),
        ia=np.arange(n) % 4,
        ib=(np.arange(n) + 1) % 4,
        drug_matrix=rng.random((4, len(BASE_NAMES))),
        recipe=compile_recipe(NAMES),
        feature_names=NAMES,
    )


def test_stream_yields_only_its_role_in_batches():
    source = _source(["train"] * 7 + ["test"] * 3 + [""] * 2)
    stream = CleanBatchStream(source, "train", batch_size=3, label_values=np.array([0, 1, 2]))
    batches = list(stream)
    assert [len(y) for _, y in batches] == [3, 3, 1]
    assert batches[0][0].shape == (3, 4) and batches[0][0].dtype == np.float32
    assert sum(len(y) for _, y in CleanBatchStream(source, "test", batch_size=8)) == 3


def test_shuffle_is_seeded_and_max_rows_caps():
    source = _source(["train"] * 20)
    a = [y for _, y in CleanBatchStream(source, "train", batch_size=20, shuffle=True, seed=1)]
    b = [y for _, y in CleanBatchStream(source, "train", batch_size=20, shuffle=True, seed=1)]
    assert np.array_equal(a[0], b[0])
    capped = list(CleanBatchStream(source, "train", batch_size=20, max_rows=5))
    assert len(capped[0][1]) == 5


def test_unseen_drug_variants_never_share_a_drug_with_train():
    rng = np.random.default_rng(1)
    ids = np.array([f"D{i}" for i in range(80)])
    a, b = rng.choice(ids, 3000), rng.choice(ids, 3000)
    keep = a != b
    pairs = pd.DataFrame({"id_a": a[keep], "id_b": b[keep], "ik_a": a[keep], "ik_b": b[keep],
                          "label": rng.integers(0, 4, keep.sum())})
    for variant in ("unseen_drug_one", "unseen_drug_both"):
        split = unseen_drug_split(pairs, variant, seed=3)
        train = split == "train"
        train_drugs = set(pairs.loc[train, "id_a"]) | set(pairs.loc[train, "id_b"])
        for role in ("validation", "test"):
            rows = split == role
            assert rows.any()
            if variant.endswith("both"):
                held_a = ~pairs.loc[rows, "id_a"].isin(train_drugs)
                held_b = ~pairs.loc[rows, "id_b"].isin(train_drugs)
                assert (held_a & held_b).all()
            else:
                unseen = ~pairs.loc[rows, "id_a"].isin(train_drugs) | ~pairs.loc[
                    rows, "id_b"].isin(train_drugs)
                assert unseen.all()


def test_summarize_runs_table(tmp_path):
    from moeddi.analysis.summarize_runs import collect, table

    rng = np.random.default_rng(0)
    for model, seed in (("moeddi", 1), ("moeddi", 2), ("tddi", 1)):
        folder = tmp_path / f"{model}_DDI2025_s{seed}"
        folder.mkdir()
        labels = rng.integers(0, 3, 200)
        probs = np.eye(3)[labels] * 0.7 + 0.1
        np.savez(folder / "test_predictions.npz", probabilities=probs, labels=labels)
    found = collect(tmp_path, "DDI2025", 50)
    assert set(found) == {"moeddi", "tddi"}
    text = table(found)
    assert "moeddi | 1,2" in text and "1.0000 ± 0.0000" in text and "(1 seed)" in text
