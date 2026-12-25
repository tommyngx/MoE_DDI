import numpy as np
import pytest
import torch

from moeddi.analysis.metrics import ClassificationMetrics


def test_metrics_perfect_predictions():
    tracker = ClassificationMetrics(3, top_k=[1, 2], calibration_bins=5)
    logits = torch.tensor([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]])
    targets = torch.tensor([0, 1, 2])
    tracker.update(logits, targets)
    aggregate, per_class = tracker.compute()
    assert aggregate["accuracy"] == 1.0
    assert aggregate["macro_f1"] == 1.0
    assert aggregate["top_2_accuracy"] == 1.0
    assert all(row["f1"] == 1.0 for row in per_class)


def test_metrics_accept_ensemble_probabilities():
    tracker = ClassificationMetrics(2, top_k=[1], calibration_bins=5)
    tracker.update_probabilities(
        torch.tensor([[0.8, 0.2], [0.1, 0.9]]),
        torch.tensor([0, 1]),
    )
    aggregate, _ = tracker.compute()
    assert aggregate["accuracy"] == 1.0


class _PerBatchReference:
    """The metrics code as it was before the batches were queued: every batch is moved to the
    host and counted at once. The queued version must give the very same numbers."""

    def __init__(self, num_classes, top_k, calibration_bins):
        self.num_classes = num_classes
        self.top_k = sorted(set(top_k))
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.top_correct = {value: 0 for value in self.top_k}
        self.total = 0
        self.bin_count = np.zeros(calibration_bins, dtype=np.int64)
        self.bin_confidence = np.zeros(calibration_bins, dtype=np.float64)
        self.bin_correct = np.zeros(calibration_bins, dtype=np.float64)

    def update_probabilities(self, probabilities, targets):
        predictions = probabilities.argmax(dim=-1)
        target_values = targets.cpu().numpy().astype(np.int64)
        predicted_values = predictions.cpu().numpy().astype(np.int64)
        np.add.at(self.confusion, (target_values, predicted_values), 1)
        self.total += len(target_values)
        max_k = min(max(self.top_k), self.num_classes)
        top_indices = probabilities.topk(max_k, dim=-1).indices
        for value in self.top_k:
            effective = min(value, self.num_classes)
            correct = top_indices[:, :effective].eq(targets.unsqueeze(1)).any(dim=1)
            self.top_correct[value] += int(correct.sum().item())
        confidence, _ = probabilities.max(dim=-1)
        confidence_values = confidence.cpu().numpy()
        correct_values = (predicted_values == target_values).astype(np.float64)
        bins = np.minimum(
            (confidence_values * len(self.bin_count)).astype(np.int64), len(self.bin_count) - 1
        )
        np.add.at(self.bin_count, bins, 1)
        np.add.at(self.bin_confidence, bins, confidence_values)
        np.add.at(self.bin_correct, bins, correct_values)


def _random_batches(seed, classes, sizes):
    generator = torch.Generator().manual_seed(seed)
    for size in sizes:
        logits = torch.randn(size, classes, generator=generator) * 2
        logits[: size // 3] = logits[: size // 3].round()  # ties in the top class
        yield torch.softmax(logits, dim=-1), torch.randint(0, classes, (size,), generator=generator)


@pytest.mark.parametrize("classes,top_k", [(7, [1, 3, 5]), (4, [1, 3, 5]), (30, [1, 5])])
def test_queued_metrics_equal_per_batch_metrics(classes, top_k):
    sizes = [16, 1, 33, 8, 64, 5]
    queued = ClassificationMetrics(classes, top_k=top_k, calibration_bins=9)
    reference = _PerBatchReference(classes, top_k, 9)
    masked = ClassificationMetrics(classes, top_k=top_k, calibration_bins=9)
    masked_reference = _PerBatchReference(classes, top_k, 9)
    for probabilities, targets in _random_batches(0, classes, sizes):
        queued.update_probabilities(probabilities, targets)
        reference.update_probabilities(probabilities, targets)
        confidence = probabilities.max(dim=-1).values
        mask = confidence >= 0.4
        masked.update_probabilities(probabilities, targets, mask=mask)
        if mask.any():  # what the engine did before: index the rows, skip an empty batch
            masked_reference.update_probabilities(probabilities[mask], targets[mask])
    queued.flush()
    masked.flush()
    for ours, theirs in ((queued, reference), (masked, masked_reference)):
        assert ours.total == theirs.total
        assert np.array_equal(ours.confusion, theirs.confusion)
        assert ours.top_correct == theirs.top_correct
        assert np.array_equal(ours.bin_count, theirs.bin_count)
        assert np.array_equal(ours.bin_confidence, theirs.bin_confidence)  # exact, not close
        assert np.array_equal(ours.bin_correct, theirs.bin_correct)


def test_compute_flushes_and_an_empty_stratum_is_all_zero():
    tracker = ClassificationMetrics(3, top_k=[1], calibration_bins=5)
    probabilities = torch.tensor([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    nothing = torch.tensor([False, False])
    tracker.update_probabilities(probabilities, torch.tensor([0, 1]), mask=nothing)
    aggregate, _ = tracker.compute()
    assert aggregate["num_samples"] == 0 and aggregate["accuracy"] == 0.0
    tracker.update_probabilities(probabilities, torch.tensor([0, 2]))
    aggregate, _ = tracker.compute()
    assert aggregate["num_samples"] == 2 and aggregate["accuracy"] == 0.5


def test_a_target_outside_the_classes_is_still_an_error():
    tracker = ClassificationMetrics(3, top_k=[1], calibration_bins=5)
    tracker.update_probabilities(torch.full((2, 3), 1 / 3), torch.tensor([0, 3]))
    with pytest.raises(IndexError):
        tracker.compute()
