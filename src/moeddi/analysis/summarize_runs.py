"""Collect finished runs into one table: mean +/- sd over seeds, per model.

Reads results/runs/<model>_<tag>_s<seed>/test_predictions.npz (from dump_predictions.py).
Reports accuracy, macro-F1 and macro-F1 on rare classes (< --low-support test rows).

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

from moeddi.analysis.bootstrap_ci import summarize
from moeddi.core.storage import runs_dir


def load_run(path: Path, low_support: int) -> dict[str, float]:
    with np.load(path) as archive:
        probabilities = archive["probabilities"].astype(np.float32)
        labels = archive["labels"].astype(np.int64)
    predictions = probabilities.argmax(axis=1)
    classes = probabilities.shape[1]
    support = np.bincount(labels, minlength=classes)
    return summarize(labels, predictions, classes, (support > 0) & (support < low_support))


def collect(runs: Path, tag: str, low_support: int) -> dict[str, list[tuple[int, dict]]]:
    pattern = re.compile(rf"^(?P<model>.+?)_{re.escape(tag)}_s(?P<seed>\d+)$")
    found: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for folder in sorted(runs.iterdir()):
        match = pattern.match(folder.name)
        dump = folder / "test_predictions.npz"
        if match and dump.is_file():
            found[match["model"]].append(
                (int(match["seed"]), load_run(dump, low_support))
            )
    return found


def table(found: dict, metrics=("accuracy", "macro_f1", "low_support_macro_f1")) -> str:
    lines = ["| Model | Seeds | " + " | ".join(metrics) + " |", "|---|---|" + "---|" * len(metrics)]
    for model, runs in found.items():
        cells = []
        for metric in metrics:
            values = np.array([r[metric] for _, r in runs], dtype=np.float64)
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
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found = collect(args.runs, args.tag, args.low_support)
    if not found:
        raise SystemExit(f"no finished runs match tag {args.tag!r} in {args.runs}")
    text = table(found)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
