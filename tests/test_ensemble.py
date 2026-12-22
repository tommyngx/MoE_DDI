import numpy as np
import torch

from moeddi.data.preprocessing import TrainStatistics
from moeddi.training.engine import evaluate_models


class ConstantModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("values", torch.tensor(logits, dtype=torch.float32))

    def forward(self, inputs):
        return self.values.unsqueeze(0).expand(len(inputs), -1)


def test_probability_ensemble_and_uncertainty_are_streamed():
    statistics = TrainStatistics(
        mean=np.zeros(2, dtype=np.float32),
        std=np.ones(2, dtype=np.float32),
        class_counts=np.asarray([2, 0]),
        label_values=np.asarray([1, 2]),
        count=2,
        schema_fingerprint="test",
    )
    config = {
        "data": {"num_classes": 2},
        "preprocessing": {"normalization": "none"},
        "evaluation": {
            "top_k": [1],
            "calibration_bins": 5,
            "confidence_thresholds": {"low": 0.1, "high": 0.9},
        },
    }
    stream = [
        (
            np.zeros((2, 2), dtype=np.float32),
            np.zeros(2, dtype=np.int64),
        )
    ]
    aggregate, _, _, embeddings, labels = evaluate_models(
        [ConstantModel([5.0, 0.0]), ConstantModel([0.0, 4.0])],
        stream,
        statistics,
        torch.device("cpu"),
        config,
    )

    assert aggregate["ensemble_size"] == 2
    assert aggregate["accuracy"] == 1.0
    assert aggregate["mean_variance"] > 0
    assert aggregate["mean_mutual_information"] > 0
    assert aggregate["confidence_strata"]["low"]["coverage"] == 1.0
    assert embeddings.shape == (0, 2)
    assert labels.shape == (0,)


def test_embedding_collection_is_bounded_per_class():
    statistics = TrainStatistics(
        mean=np.zeros(2, dtype=np.float32),
        std=np.ones(2, dtype=np.float32),
        class_counts=np.asarray([10, 10]),
        label_values=np.asarray([1, 2]),
        count=20,
        schema_fingerprint="test",
    )
    config = {
        "data": {"num_classes": 2},
        "preprocessing": {"normalization": "none"},
        "evaluation": {
            "top_k": [1],
            "calibration_bins": 5,
            "tsne_max_samples_per_class": 1,
        },
    }
    stream = [
        (
            np.arange(12, dtype=np.float32).reshape(6, 2),
            np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64),
        )
    ]

    _, _, _, embeddings, labels = evaluate_models(
        [ConstantModel([1.0, 0.0])],
        stream,
        statistics,
        torch.device("cpu"),
        config,
        collect_embeddings=True,
    )

    assert embeddings.shape == (2, 2)
    np.testing.assert_array_equal(np.sort(labels), [0, 1])
