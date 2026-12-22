import numpy as np
import pandas as pd

from moeddi.build.compute_features import (
    BASE_INDEX,
    BASE_NAMES,
    compile_recipe,
    drug_descriptors,
    features_for_pairs,
    pair_features,
)

NAMES = ["LabuteASA", "MTPSAex", "LabuteASA+LabuteASA", "LabuteASA*MTPSA", "MTPSA*LabuteASA"]


def test_sixty_descriptors_and_bad_smiles_is_nan():
    assert len(BASE_NAMES) == 60 and len(set(BASE_NAMES)) == 60
    assert drug_descriptors("CCO").shape == (60,)
    assert np.isnan(drug_descriptors("not a smiles")).all()


def test_pair_formulas_follow_tddi_convention():
    da = np.arange(60, dtype=float)[None, :] + 1
    db = np.arange(60, dtype=float)[None, :] + 100
    out = pair_features(da, db, compile_recipe(NAMES))[0]
    la, mt = BASE_INDEX["LabuteASA"], BASE_INDEX["MTPSA"]
    assert out[0] == da[0, la]  # plain name = drug a
    assert out[1] == db[0, mt]  # "ex" suffix = drug b
    assert out[2] == da[0, la] + db[0, la]
    assert out[3] == da[0, la] * db[0, mt]
    assert out[4] == da[0, mt] * db[0, la]  # products are ordered (a first)


def test_features_for_pairs_flags_missing_descriptors():
    table = pd.DataFrame(
        [["D", "A", *drug_descriptors("CCO")], ["D", "B", *drug_descriptors("bad")]],
        columns=["dataset", "id", *BASE_NAMES],
    )
    pairs = pd.DataFrame({"dataset": ["D", "D"], "id_a": ["A", "A"], "id_b": ["A", "B"]})
    x, keep = features_for_pairs(pairs, table, compile_recipe(NAMES))
    assert keep.tolist() == [True, False]
    assert np.isnan(x[1]).all() and not np.isnan(x[0]).any()
