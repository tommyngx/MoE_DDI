import numpy as np

from moeddi.analysis.bootstrap_ci import confusion_counts, paired_bootstrap, per_class_f1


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
