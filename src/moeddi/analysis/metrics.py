from __future__ import annotations

import numpy as np
import torch

# Rows kept on the device before they are folded into the host counters; a flush moves a few
# bytes per row, so a whole validation split (about 160,000 rows) is one flush.
MAX_PENDING_ROWS = 1 << 20


class ClassificationMetrics:
    """Confusion matrix, top-k accuracy and calibration bins of a stream of batches.

    `update_probabilities` only queues small per-row summaries (target, prediction, top-k
    indices, confidence) on the device: no transfer and no host work per batch, so the GPU is
    never made to wait. `flush` (called by `compute`) folds everything into the host counters
    with the same operations, in the same row order, as a per-batch update would use.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        top_k: list[int] | tuple[int, ...] = (1, 3, 5),
        calibration_bins: int = 15,
    ) -> None:
        self.num_classes = num_classes
        self.top_k = sorted(set(top_k))
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.top_correct = {value: 0 for value in self.top_k}
        self.total = 0
        self.bin_count = np.zeros(calibration_bins, dtype=np.int64)
        self.bin_confidence = np.zeros(calibration_bins, dtype=np.float64)
        self.bin_correct = np.zeros(calibration_bins, dtype=np.float64)
        self._pending: list[tuple] = []
        self._pending_rows = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        probabilities = torch.softmax(logits.detach(), dim=-1)
        self.update_probabilities(probabilities, targets)

    def summarize(self, probabilities: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """(prediction, top-k indices, confidence) of every row. Trackers that count the same
        batch (the whole batch and its confidence strata) can share one summary."""
        probabilities = probabilities.detach()
        max_k = min(max(self.top_k), self.num_classes)
        confidence, _ = probabilities.max(dim=-1)
        return (
            probabilities.argmax(dim=-1),
            probabilities.topk(max_k, dim=-1).indices,
            confidence,
        )

    def update_probabilities(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
        summary: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """Count a batch. `mask` (bool, one entry per row) counts only the marked rows; it
        replaces `probabilities[mask]` so that no batch has to be indexed on the device.
        `summary` is `summarize(probabilities)` when the caller already has it."""
        if probabilities.ndim != 2 or probabilities.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected probabilities with shape (N, {self.num_classes})"
            )
        if probabilities.shape[0] != targets.shape[0]:
            raise ValueError("Probabilities and targets must have the same batch size")
        predictions, top_indices, confidence = summary or self.summarize(probabilities)
        self._pending.append((targets.detach(), predictions, top_indices, confidence, mask))
        self._pending_rows += int(targets.shape[0])
        if self._pending_rows >= MAX_PENDING_ROWS:
            self.flush()

    def flush(self) -> None:
        """Fold the queued batches into the counters (one transfer per kind of summary)."""
        if not self._pending:
            return
        pending, self._pending, self._pending_rows = self._pending, [], 0
        target_values = torch.cat([item[0] for item in pending]).cpu().numpy().astype(np.int64)
        predicted_values = torch.cat([item[1] for item in pending]).cpu().numpy().astype(np.int64)
        top_indices = torch.cat([item[2] for item in pending]).cpu().numpy()
        confidence_values = torch.cat([item[3] for item in pending]).cpu().numpy()
        if any(item[4] is not None for item in pending):
            keep = (
                torch.cat(
                    [
                        item[4]
                        if item[4] is not None
                        else torch.ones_like(item[0], dtype=torch.bool)
                        for item in pending
                    ]
                )
                .cpu()
                .numpy()
            )
            target_values = target_values[keep]
            predicted_values = predicted_values[keep]
            top_indices = top_indices[keep]
            confidence_values = confidence_values[keep]
        if not len(target_values):
            return
        classes = self.num_classes
        if target_values.min() < 0 or target_values.max() >= classes:
            raise IndexError(f"target outside 0..{classes - 1}")
        self.confusion += np.bincount(
            target_values * classes + predicted_values, minlength=classes * classes
        ).reshape(classes, classes)
        self.total += len(target_values)
        for value in self.top_k:
            effective = min(value, self.num_classes)
            correct = (top_indices[:, :effective] == target_values[:, None]).any(axis=1)
            self.top_correct[value] += int(correct.sum())

        correct_values = (predicted_values == target_values).astype(np.float64)
        bins = np.minimum(
            (confidence_values * len(self.bin_count)).astype(np.int64),
            len(self.bin_count) - 1,
        )
        np.add.at(self.bin_count, bins, 1)
        np.add.at(self.bin_confidence, bins, confidence_values)
        np.add.at(self.bin_correct, bins, correct_values)

    def compute(self) -> tuple[dict[str, float], list[dict[str, float | int]]]:
        self.flush()
        true_positive = np.diag(self.confusion).astype(np.float64)
        support = self.confusion.sum(axis=1).astype(np.float64)
        predicted = self.confusion.sum(axis=0).astype(np.float64)
        precision = np.divide(
            true_positive,
            predicted,
            out=np.zeros_like(true_positive),
            where=predicted > 0,
        )
        recall = np.divide(
            true_positive,
            support,
            out=np.zeros_like(true_positive),
            where=support > 0,
        )
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        observed = support > 0
        macro_precision = float(precision[observed].mean()) if observed.any() else 0.0
        macro_recall = float(recall[observed].mean()) if observed.any() else 0.0
        macro_f1 = float(f1[observed].mean()) if observed.any() else 0.0
        weighted_precision = (
            float(np.average(precision, weights=support)) if support.sum() else 0.0
        )
        weighted_recall = (
            float(np.average(recall, weights=support)) if support.sum() else 0.0
        )
        weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
        accuracy = float(true_positive.sum() / self.total) if self.total else 0.0

        expected_calibration_error = 0.0
        for index, count in enumerate(self.bin_count):
            if count == 0 or self.total == 0:
                continue
            mean_confidence = self.bin_confidence[index] / count
            mean_accuracy = self.bin_correct[index] / count
            expected_calibration_error += count / self.total * abs(
                mean_accuracy - mean_confidence
            )

        aggregate = {
            "num_samples": int(self.total),
            "accuracy": accuracy,
            "micro_f1": accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall,
            "weighted_f1": weighted_f1,
            "ece": float(expected_calibration_error),
        }
        aggregate.update(
            {
                f"top_{value}_accuracy": self.top_correct[value] / self.total
                if self.total
                else 0.0
                for value in self.top_k
            }
        )
        per_class = [
            {
                "class": class_index,
                "precision": float(precision[class_index]),
                "recall": float(recall[class_index]),
                "f1": float(f1[class_index]),
                "support": int(support[class_index]),
            }
            for class_index in range(self.num_classes)
        ]
        return aggregate, per_class
