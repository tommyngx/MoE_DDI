import numpy as np

from moeddi.analysis.bootstrap_ci import (
    confusion_counts,
    paired_bootstrap,
    per_class_f1,
    summarize,
    support_groups,
)


def test_macro_f1_matches_hand_computation():
    labels = np.array([0, 0, 1, 1, 2])
    predictions = np.array([0, 1, 1, 1, 0])
    f1, support = per_class_f1(confusion_counts(labels, predictions, 3))
    np.testing.assert_allclose(f1, [0.5, 0.8, 0.0])
    np.testing.assert_array_equal(support, [2, 2, 1])


def test_paired_bootstrap_detects_a_clearly_better_model_and_is_reproducible():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=600)
    worse = np.where(rng.random(600) < 0.55, labels, rng.integers(0, 4, size=600))
    better = np.where(rng.random(600) < 0.9, labels, rng.integers(0, 4, size=600))
    first = paired_bootstrap(labels, worse, better, 4, resamples=200, low_support=200, seed=1)
    again = paired_bootstrap(labels, worse, better, 4, resamples=200, low_support=200, seed=1)
    assert first == again
    difference = first["difference_b_minus_a"]["macro_f1"]
    assert difference["ci95_low"] > 0
    assert difference["fraction_not_better"] == 0.0


def test_identical_models_have_a_zero_difference_interval():
    labels = np.arange(100) % 5
    result = paired_bootstrap(labels, labels, labels, 5, resamples=50)
    difference = result["difference_b_minus_a"]["accuracy"]
    assert difference["ci95_low"] == difference["ci95_high"] == 0.0


def test_head_medium_tail_groups_follow_the_training_rows():
    groups = support_groups(np.array([5, 19, 20, 100, 101, 5000]))
    assert groups["tail"].tolist() == [True, True, False, False, False, False]
    assert groups["medium"].tolist() == [False, False, True, True, False, False]
    assert groups["head"].tolist() == [False, False, False, False, True, True]
    # every class is in exactly one group
    assert (groups["tail"] ^ groups["medium"] ^ groups["head"]).all()


def test_group_macro_f1_is_the_mean_f1_of_the_group_classes_that_have_test_rows():
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 3])
    predictions = np.array([0, 0, 0, 1, 1, 1, 0, 3])  # class 2 is always missed
    groups = support_groups(np.array([500, 60, 4, 3, 2]))  # class 4 has no test row
    result = summarize(labels, predictions, 5, np.zeros(5, dtype=bool), groups)
    f1, _ = per_class_f1(confusion_counts(labels, predictions, 5))
    assert result["macro_f1_head"] == f1[0] and result["macro_f1_medium"] == f1[1]
    assert result["macro_f1_tail"] == (f1[2] + f1[3]) / 2 == 0.5  # class 4 is left out
    assert result["macro_f1"] == f1[:4].mean()


def test_groups_add_intervals_and_leave_the_other_numbers_as_they_were():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 6, 3000)
    worse = np.where(rng.random(3000) < 0.5, labels, rng.integers(0, 6, 3000))
    better = np.where((labels >= 4) | (rng.random(3000) < 0.5), labels, worse)  # tail fixed
    groups = support_groups(np.array([900, 800, 60, 50, 9, 7]))
    plain = paired_bootstrap(labels, worse, better, 6, resamples=120, seed=2)
    grouped = paired_bootstrap(labels, worse, better, 6, resamples=120, seed=2, groups=groups)
    for key, value in plain["difference_b_minus_a"].items():  # same resamples, same numbers
        assert grouped["difference_b_minus_a"][key] == value
    tail = grouped["difference_b_minus_a"]["macro_f1_tail"]
    assert tail["ci95_low"] > 0 and tail["fraction_not_better"] == 0.0
    assert grouped["groups"]["tail"]["classes"] == 2
    assert grouped["groups"]["tail"]["test_rows"] == int(np.isin(labels, [4, 5]).sum())
    assert plain["groups"] == {}
