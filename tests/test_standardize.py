import pandas as pd

from moeddi.build.standardize import (
    add_structure_keys,
    cross_dataset_audit,
    unordered_key,
    within_dataset_audit,
)


def _pairs(rows):
    frame = pd.DataFrame(rows, columns=["id_a", "id_b", "label_raw", "split"])
    frame["smiles_a"] = "C"
    frame["smiles_b"] = "CC"
    frame["pair_key"] = unordered_key(frame["id_a"], frame["id_b"])
    return frame


def test_unordered_key_ignores_order():
    a = pd.Series(["DB2", "DB1"])
    b = pd.Series(["DB1", "DB2"])
    keys = unordered_key(a, b)
    assert keys.iloc[0] == keys.iloc[1]


def test_within_dataset_audit_counts_duplicates_and_leakage():
    pairs = _pairs(
        [
            ("A", "B", "1", "train"),
            ("B", "A", "2", "test"),  # reversed order, other label, leaks to test
            ("A", "B", "1", "train"),  # exact duplicate of the first row
            ("C", "D", "3", "validation"),
            ("E", "E", "3", "train"),  # self pair
        ]
    )
    report = within_dataset_audit(pairs)
    assert report["rows"] == 5
    assert report["exact_duplicate_rows"] == 1
    assert report["unordered_pairs_in_both_orders"] == 1
    assert report["both_orders_with_different_labels"] == 1
    assert report["self_pairs"] == 1
    assert report["test_rows_whose_pair_is_in_train"] == 1
    assert report["validation_rows_whose_pair_is_in_train"] == 0


def test_cross_dataset_audit_matches_pairs_by_structure_key():
    drugs = pd.DataFrame({"id": ["A", "B", "X", "Y"], "inchikey14": ["k1", "k2", "k1", "k2"]})
    first = add_structure_keys(_pairs([("A", "B", "1", "train")]), drugs)
    second = add_structure_keys(_pairs([("Y", "X", "9", "test")]), drugs)
    first["split"] = "train"
    report = cross_dataset_audit({"first": first, "second": second})["first vs second"]
    assert report["shared_unordered_pairs"] == 1
    assert report["second_test_pairs_seen_in_first_train"] == 1
