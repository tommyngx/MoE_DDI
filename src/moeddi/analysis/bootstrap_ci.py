"""Paired bootstrap confidence intervals between two prediction dumps.

Takes two ``.npz`` files written by ``dump_predictions.py`` on the same test
set (same rows, same order) and resamples test pairs with replacement. Reports
the difference in accuracy, macro-F1 and low-support macro-F1 (classes with
fewer than ``--low-support`` test examples) with a 95 % percentile interval and
the fraction of resamples where the second model is not better.

Dumps that carry ``train_counts`` also get macro-F1 over the head, medium and tail classes
(more than ``--many``, ``--few`` to ``--many``, fewer than ``--few`` TRAINING rows): the
long-tail question is asked on the tail group, with its own interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def confusion_counts(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
    flat = labels.astype(np.int64) * num_classes + predictions.astype(np.int64)
    return np.bincount(flat, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def per_class_f1(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    denominator = support + predicted
    f1 = np.divide(
        2 * true_positive, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    return f1, support


def support_groups(
    train_counts: np.ndarray, few: int = 20, many: int = 100
) -> dict[str, np.ndarray]:
    """Classes by their number of TRAINING rows: head (> many), medium, tail (< few).

    20 and 100 are the usual long-tail cut points (few-, medium- and many-shot)."""
    counts = np.asarray(train_counts)
    return {
        "head": counts > many,
        "medium": (counts >= few) & (counts <= many),
        "tail": counts < few,
    }


def summarize(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int,
    low_support_mask: np.ndarray,
    groups: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    confusion = confusion_counts(labels, predictions, num_classes)
    f1, support = per_class_f1(confusion)
    present = support > 0
    low = low_support_mask & present
    result = {
        "accuracy": float((labels == predictions).mean()),
        # Macro-F1 over classes present in this (re)sample, as sklearn does by default
        # for labels that occur in y_true.
        "macro_f1": float(f1[present].mean()),
        "low_support_macro_f1": float(f1[low].mean()) if low.any() else float("nan"),
    }
    for name, mask in (groups or {}).items():
        chosen = mask & present
        result[f"macro_f1_{name}"] = float(f1[chosen].mean()) if chosen.any() else float("nan")
    return result


def paired_bootstrap(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    num_classes: int,
    *,
    resamples: int = 1000,
    low_support: int = 50,
    seed: int = 2026,
    groups: dict[str, np.ndarray] | None = None,
) -> dict:
    if not (len(labels) == len(predictions_a) == len(predictions_b)):
        raise ValueError("Prediction dumps must cover the same rows in the same order")
    support = np.bincount(labels.astype(np.int64), minlength=num_classes)
    # The low-support class set is fixed from the full test set, not re-derived per resample.
    low_mask = (support > 0) & (support < low_support)
    rng = np.random.default_rng(seed)
    point_a = summarize(labels, predictions_a, num_classes, low_mask, groups)
    point_b = summarize(labels, predictions_b, num_classes, low_mask, groups)
    differences: dict[str, list[float]] = {key: [] for key in point_a}
    for _ in range(resamples):
        index = rng.integers(0, len(labels), size=len(labels))
        sample_a = summarize(labels[index], predictions_a[index], num_classes, low_mask, groups)
        sample_b = summarize(labels[index], predictions_b[index], num_classes, low_mask, groups)
        for key in differences:
            differences[key].append(sample_b[key] - sample_a[key])
    result: dict = {
        "num_pairs": int(len(labels)),
        "resamples": resamples,
        "low_support_threshold": low_support,
        "num_low_support_classes": int(low_mask.sum()),
        # classes of each training-size group that have test rows, and those test rows
        "groups": {
            name: {
                "classes": int((mask & (support > 0)).sum()),
                "test_rows": int(support[mask].sum()),
            }
            for name, mask in (groups or {}).items()
        },
        "model_a": point_a,
        "model_b": point_b,
        "difference_b_minus_a": {},
    }
    for key, values in differences.items():
        array = np.asarray(values, dtype=np.float64)
        array = array[~np.isnan(array)]
        if array.size == 0:
            # e.g. no class falls under the low-support threshold in this test set
            result["difference_b_minus_a"][key] = None
            continue
        result["difference_b_minus_a"][key] = {
            "point": point_b[key] - point_a[key],
            "ci95_low": float(np.percentile(array, 2.5)),
            "ci95_high": float(np.percentile(array, 97.5)),
            "fraction_not_better": float((array <= 0).mean()),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap between two prediction dumps")
    parser.add_argument("--a", required=True, help="Baseline .npz (e.g. T-DDI)")
    parser.add_argument("--b", required=True, help="Compared .npz (e.g. MoEDDI)")
    parser.add_argument("--out", required=True, help="Output .json path")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--low-support", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--few", type=int, default=20, help="tail: fewer training rows")
    parser.add_argument("--many", type=int, default=100, help="head: more training rows")
    args = parser.parse_args()
    dump_a = np.load(args.a)
    dump_b = np.load(args.b)
    if not np.array_equal(dump_a["labels"], dump_b["labels"]):
        raise ValueError("The two dumps have different labels: they are not the same test set")
    num_classes = dump_a["probabilities"].shape[1]
    result = paired_bootstrap(
        dump_a["labels"],
        dump_a["probabilities"].argmax(axis=1),
        dump_b["probabilities"].argmax(axis=1),
        num_classes,
        resamples=args.resamples,
        low_support=args.low_support,
        seed=args.seed,
        groups=(
            support_groups(dump_a["train_counts"], args.few, args.many)
            if "train_counts" in dump_a.files
            else None
        ),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["difference_b_minus_a"], indent=2))


if __name__ == "__main__":
    main()
