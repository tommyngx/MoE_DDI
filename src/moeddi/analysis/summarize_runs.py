"""Collect finished runs into one table: mean +/- sd over seeds, per model.

Reads results/runs/<model>_<tag>_s<seed>/test_predictions.npz (from dump_predictions.py).
Reports accuracy, macro-F1, macro-F1 over the head / medium / tail classes (by TRAINING rows:
more than --many, --few to --many, fewer than --few) and macro-F1 on classes with fewer than
--low-support test rows.

Run:  python -m moeddi.analysis.summarize_runs --tag DDI2025 [--out results/summary_DDI2025.md]
      --tag = the part after the model name: DDI2025, DDI2025_e40,
      DDI2025_unseen_drug_one_s2026, ...
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from moeddi.analysis.bootstrap_ci import summarize, support_groups
from moeddi.core.storage import runs_dir


def load_run(path: Path, low_support: int, few: int = 20, many: int = 100) -> dict[str, float]:
    with np.load(path) as archive:
        probabilities = archive["probabilities"].astype(np.float32)
        labels = archive["labels"].astype(np.int64)
        train_counts = archive["train_counts"] if "train_counts" in archive.files else None
    predictions = probabilities.argmax(axis=1)
    classes = probabilities.shape[1]
    support = np.bincount(labels, minlength=classes)
    groups = None if train_counts is None else support_groups(train_counts, few, many)
    result = summarize(
        labels, predictions, classes, (support > 0) & (support < low_support), groups
    )
    for name, mask in (groups or {}).items():  # for the note under the table
        result[f"classes_{name}"] = int((mask & (support > 0)).sum())
        result[f"test_rows_{name}"] = int(support[mask].sum())
    return result


METRICS = (
    "accuracy",
    "macro_f1",
    "macro_f1_head",
    "macro_f1_medium",
    "macro_f1_tail",
    "low_support_macro_f1",
)


def group_note(found: dict, few: int, many: int) -> str:
    """What the three groups are, and how little test data the tail has."""
    for runs in found.values():
        for _, result in runs:
            if "classes_tail" in result:
                sizes = ", ".join(
                    f"{name}: {result[f'classes_{name}']} classes with "
                    f"{result[f'test_rows_{name}']:,} test rows"
                    for name in ("head", "medium", "tail")
                )
                return (
                    f"Groups by training rows (head > {many}, medium {few} to {many}, "
                    f"tail < {few}): {sizes}. A group with few test rows moves in big steps: "
                    "read it with the interval of moeddi.analysis.bootstrap_ci."
                )
    return (
        "No head / medium / tail columns: these dumps were written before train_counts was "
        "stored (run moeddi.training.dump_predictions again)."
    )


def collect(
    runs: Path, tag: str, low_support: int, few: int = 20, many: int = 100
) -> dict[str, list[tuple[int, dict]]]:
    pattern = re.compile(rf"^(?P<model>.+?)_{re.escape(tag)}_s(?P<seed>\d+)$")
    found: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for folder in sorted(runs.iterdir()):
        match = pattern.match(folder.name)
        dump = folder / "test_predictions.npz"
        if match and dump.is_file():
            found[match["model"]].append(
                (int(match["seed"]), load_run(dump, low_support, few, many))
            )
    return found


def table(found: dict, metrics=METRICS) -> str:
    lines = ["| Model | Seeds | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for model, runs in found.items():
        cells = []
        for metric in metrics:
            values = np.array([r.get(metric, np.nan) for _, r in runs], dtype=np.float64)
            values = values[~np.isnan(values)]
            if values.size == 0:
                cells.append("n/a")
            elif values.size == 1:
                cells.append(f"{values[0]:.4f} (1 seed)")
            else:
                cells.append(f"{values.mean():.4f} ± {values.std(ddof=1):.4f}")
        seeds = ",".join(str(seed) for seed, _ in sorted(runs, key=lambda item: item[0]))
        lines.append(f"| {model} | {seeds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=runs_dir(), type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--low-support", type=int, default=50)
    parser.add_argument("--few", type=int, default=20, help="tail: fewer training rows")
    parser.add_argument("--many", type=int, default=100, help="head: more training rows")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = collect(args.runs, args.tag, args.low_support, args.few, args.many)
    if not found:
        raise SystemExit(f"no finished runs match tag {args.tag!r} in {args.runs}")
    text = table(found) + "\n\n" + group_note(found, args.few, args.many)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
