"""The device feature builder must give the same numbers as the host path, bit for bit."""

import numpy as np
import pytest
import torch

from moeddi.build.compute_features import BASE_NAMES, compile_recipe
from moeddi.data import clean_data
from moeddi.data.clean_data import CleanBatchStream, CleanSource
from moeddi.data.device_features import ENV, DeviceFeatures, make_feature_builder
from moeddi.data.preprocessing import TrainStatistics

CPU = torch.device("cpu")


def _all_names(rng):
    names = (
        list(BASE_NAMES)
        + [f"{name}ex" for name in BASE_NAMES]
        + [f"{name}+{name}" for name in BASE_NAMES]
        + [f"{left}*{right}" for left in BASE_NAMES for right in BASE_NAMES]
    )
    return [names[i] for i in rng.permutation(len(names))]  # the released column order is mixed


def _source(rng, names, n=240, drugs=25):
    # three-decimal values like the released table; the integers make many products land on
    # exact rounding ties (x.xxx5), the case where two rounding rules would disagree
    table = rng.integers(-4000, 4000, size=(drugs, len(BASE_NAMES))) / 1000.0
    table[: drugs // 2] = np.round(rng.normal(size=(drugs // 2, len(BASE_NAMES))) * 30, 3)
    return CleanSource(
        dataset="D",
        labels=rng.integers(0, 6, n),
        split=np.asarray(["train"] * (n // 2) + ["validation"] * (n // 4) + ["test"] * (n // 4)
                         + [""] * (n - 2 * (n // 2)), dtype=object),
        ia=rng.integers(0, drugs, n),
        ib=rng.integers(0, drugs, n),
        drug_matrix=table,
        recipe=compile_recipe(names),
        feature_names=names,
    )


def test_device_features_equal_host_features_for_the_full_recipe():
    rng = np.random.default_rng(0)
    source = _source(rng, _all_names(rng))
    builder = DeviceFeatures(source, CPU)
    rows = rng.permutation(len(source.labels))
    built = builder(source.ia[rows], source.ib[rows])
    assert built.dtype == torch.float32 and built.shape == (len(rows), 3780)
    assert np.array_equal(built.numpy(), source.features(rows))
    same, worst = builder.verify(source, rows)
    assert same and worst == 0.0


def test_device_features_equal_host_features_for_a_short_recipe():
    rng = np.random.default_rng(1)
    names = ["LabuteASA", "MTPSAex", "LabuteASA+LabuteASA", "LabuteASA*MTPSA", "MTPSA*LabuteASA"]
    source = _source(rng, names)
    rows = np.arange(len(source.labels))
    built = DeviceFeatures(source, CPU)(source.ia[rows], source.ib[rows])
    assert np.array_equal(built.numpy(), source.features(rows))


def test_device_standardization_equals_the_statistics_transform():
    rng = np.random.default_rng(2)
    source = _source(rng, _all_names(rng))
    host = source.features(np.arange(100))
    mean = host.mean(axis=0).astype(np.float32)
    std = (host.std(axis=0) + 0.5).astype(np.float32)
    statistics = TrainStatistics(
        mean=mean, std=std, class_counts=np.ones(6, dtype=np.int64),
        label_values=np.arange(6), count=100, schema_fingerprint="x",
    )
    builder = DeviceFeatures(source, CPU, mean=mean, std=std)
    rows = np.arange(100)
    built = builder(source.ia[rows], source.ib[rows]).numpy()
    assert np.array_equal(built, statistics.transform(source.features(rows), "standardize"))


def test_calls_of_any_size_and_mode_give_the_host_numbers_and_never_share_memory():
    rng = np.random.default_rng(6)
    source = _source(rng, _all_names(rng))
    rows = rng.permutation(len(source.labels))
    expected = source.features(rows)
    for first_inside in (True, False):  # the buffers are made by the first call, in either mode
        builder = DeviceFeatures(source, CPU)
        kept, start = [], 0
        for step, size in enumerate((5, 3, 64, 1, 9, 40, 2)):  # the buffers grow and are reused
            part = rows[start : start + size]
            start += size
            if (step % 2 == 0) == first_inside:
                with torch.inference_mode():
                    kept.append(builder(source.ia[part], source.ib[part]))
            else:
                kept.append(builder(source.ia[part], source.ib[part]))
        # every result still holds its own numbers after the later calls reused the buffers
        assert np.array_equal(torch.cat(kept).numpy(), expected[:start])


@pytest.mark.parametrize("group_rows", [1, 5, 10, 12, 1000])
def test_device_batches_are_the_host_batches(monkeypatch, group_rows):
    rng = np.random.default_rng(3)
    source = _source(rng, _all_names(rng)[:300], n=200)
    monkeypatch.setattr(clean_data, "CHUNK_ROWS", 17)  # 17 is not a multiple of 5: short batches
    monkeypatch.setattr(clean_data, "GROUP_ROWS", group_rows)  # 1, 2 or all batches per call
    builder = DeviceFeatures(source, CPU)
    for shuffle, max_rows in ((False, None), (True, None), (True, 33)):
        def make(shuffle=shuffle, max_rows=max_rows):
            return CleanBatchStream(
                source, "train", batch_size=5, shuffle=shuffle, seed=4, max_rows=max_rows,
                label_values=np.arange(6),
            )

        host = list(make())
        device = list(make().device_batches(builder))  # all kept: later calls must not change them
        assert [len(labels) for _, labels in host] == [len(labels) for _, _, labels in device]
        for (features, labels), (inputs, targets, device_labels) in zip(host, device, strict=True):
            assert np.array_equal(features, inputs.numpy())
            assert np.array_equal(labels, device_labels)
            assert np.array_equal(labels, targets.numpy())


def _clean_config(normalization="none"):
    return {
        "data": {"source": "clean", "device_features": "auto"},
        "preprocessing": {"normalization": normalization},
    }


@pytest.fixture
def source(monkeypatch):
    rng = np.random.default_rng(5)
    source = _source(rng, _all_names(rng)[:500])
    monkeypatch.setattr(clean_data, "source_from_config", lambda config: source)
    monkeypatch.delenv(ENV, raising=False)
    return source


def test_builder_is_offered_when_it_matches_and_switched_off_by_the_environment(
    source, monkeypatch
):
    messages = []
    assert make_feature_builder(_clean_config(), CPU, log=messages.append) is not None
    assert "identical to the host path" in messages[0]
    monkeypatch.setenv(ENV, "off")
    assert make_feature_builder(_clean_config(), CPU) is None
    assert make_feature_builder({"data": {"source": "csv"}, "preprocessing": {}}, CPU) is None


def test_a_builder_that_differs_from_the_host_path_is_refused(source, monkeypatch):
    original = DeviceFeatures.__call__
    monkeypatch.setattr(
        DeviceFeatures, "__call__", lambda self, ia, ib: original(self, ia, ib) + 1e-3
    )
    messages = []
    assert make_feature_builder(_clean_config(), CPU, log=messages.append) is None
    assert "differs from the host result" in messages[0]
    monkeypatch.setenv(ENV, "on")
    with pytest.raises(RuntimeError, match="required"):
        make_feature_builder(_clean_config(), CPU)


def test_standardize_needs_statistics_else_host_path(source):
    messages = []
    assert make_feature_builder(_clean_config("standardize"), CPU, log=messages.append) is None
    assert "needs the training statistics" in messages[0]
