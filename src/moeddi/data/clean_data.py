"""Training data source built from the clean tables (no 19 GB CSVs).

A config switches to it with `data.source: clean` (see `apply_clean_source`); the rest of
the pipeline then sees the same (features, labels) batches as with the CSV stream. The
3,780 T-DDI features are rebuilt per chunk from 60 stored values per drug.

Optional split variants (unseen drugs) are row-aligned files made by
make_variant_splits.py; a variant replaces the `split` column of the clean table.
"""

from __future__ import annotations

import functools
import json
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from moeddi.build.compute_features import BASE_NAMES, compile_recipe, pair_features
from moeddi.core.schema import DEFAULT_METADATA_COLUMNS, DatasetSchema, schema_from_columns
from moeddi.data.stream import encode_labels

ROLES = ("train", "validation", "test")
CHUNK_ROWS = 16384
# Pairs whose features one device call builds (`device_batches`): 8 batches of 256. The block
# and its two scratch buffers take about 0.12 GB on the device.
GROUP_ROWS = 2048


def is_clean(config: dict) -> bool:
    return config["data"].get("source", "csv") == "clean"


def clean_root(config: dict) -> Path:
    from moeddi.core.config import resolve_project_path

    return resolve_project_path(config, config["data"]["clean_dir"])


def variant_path(std: Path, dataset: str, variant: str) -> Path:
    return std / "clean" / "variants" / f"{dataset}_{variant}.npy"


@dataclass
class CleanSource:
    dataset: str
    labels: np.ndarray  # encoded 0..C-1 as in the clean table (before train-vocabulary mapping)
    split: np.ndarray  # "train" | "validation" | "test" | "" (excluded)
    ia: np.ndarray  # drug row index for drug a
    ib: np.ndarray
    drug_matrix: np.ndarray  # (n_drugs, 60)
    recipe: tuple
    feature_names: list[str]

    def rows(self, role: str) -> np.ndarray:
        return np.flatnonzero(self.split == role)

    def features(self, rows: np.ndarray) -> np.ndarray:
        x = pair_features(self.drug_matrix[self.ia[rows]], self.drug_matrix[self.ib[rows]],
                          self.recipe)
        return x.astype(np.float32)


def load_clean_source(std: Path, dataset: str, variant: str | None = None) -> CleanSource:
    pairs = pd.read_parquet(
        std / "clean" / f"pairs_{dataset}.parquet",
        columns=["id_a", "id_b", "label", "split"],
    )
    drugs = pd.read_parquet(std / "drug_descriptors.parquet")
    drugs = drugs[drugs["dataset"] == dataset].reset_index(drop=True)
    index = pd.Series(np.arange(len(drugs)), index=drugs["id"].to_numpy())
    ia = pairs["id_a"].map(index).to_numpy()
    ib = pairs["id_b"].map(index).to_numpy()
    matrix = drugs[BASE_NAMES].to_numpy(dtype=np.float64)
    usable = ~(np.isnan(matrix).any(axis=1))
    good = np.zeros(len(pairs), dtype=bool)
    known = ~(pd.isna(ia) | pd.isna(ib))
    good[known] = usable[ia[known].astype(int)] & usable[ib[known].astype(int)]
    split = pairs["split"].to_numpy(dtype=object).copy()
    if variant:
        override = np.load(variant_path(std, dataset, variant), allow_pickle=False)
        if len(override) != len(pairs):
            raise ValueError(f"Variant {variant} is not aligned with the clean table")
        split = override.astype(object)
    split[~good] = ""
    names = [line.strip() for line in (std / "feature_names.txt").read_text().splitlines()
             if line.strip()]
    return CleanSource(
        dataset=dataset,
        labels=pairs["label"].to_numpy(dtype=np.int64),
        split=split,
        ia=np.where(known, ia, 0).astype(np.int64),
        ib=np.where(known, ib, 0).astype(np.int64),
        drug_matrix=np.nan_to_num(matrix, nan=0.0),
        recipe=compile_recipe(names),
        feature_names=names,
    )


def clean_schema(config: dict) -> DatasetSchema:
    names = [line.strip() for line in
             (clean_root(config) / "feature_names.txt").read_text().splitlines() if line.strip()]
    columns = [*DEFAULT_METADATA_COLUMNS, *names, config["data"]["target_column"]]
    return schema_from_columns(
        columns,
        target_column=config["data"]["target_column"],
        expected_num_features=config["data"]["expected_num_features"],
        source="clean feature_names.txt",
    )


def _file_stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@functools.lru_cache(maxsize=4)
def _cached_source(
    std: str, dataset: str, variant: str | None, stamp: tuple[tuple[int, int], ...]
) -> CleanSource:
    """One CleanSource per tables folder and split variant. `stamp` is only the cache key:
    it changes when a table file changes, so a rewritten file is read again."""
    return load_clean_source(Path(std), dataset, variant)


def source_from_config(config: dict) -> CleanSource:
    """The config's tables, read once per process (every epoch makes new streams)."""
    data = config["data"]
    std = clean_root(config)
    dataset, variant = data["clean_dataset"], data.get("clean_variant")
    files = [
        std / "clean" / f"pairs_{dataset}.parquet",
        std / "drug_descriptors.parquet",
        std / "feature_names.txt",
    ]
    if variant:
        files.append(variant_path(std, dataset, variant))
    return _cached_source(str(std), dataset, variant, tuple(_file_stamp(path) for path in files))


def discover_clean_labels(source: CleanSource) -> np.ndarray:
    return np.unique(source.labels[source.rows("train")]).astype(np.int64)


class CleanBatchStream:
    """Iterable of (features float32, labels int64) batches for one role."""

    def __init__(
        self,
        source: CleanSource,
        role: str,
        *,
        batch_size: int,
        max_rows: int | None = None,
        shuffle: bool = False,
        seed: int = 0,
        label_values: np.ndarray | None = None,
    ) -> None:
        self.source = source
        self.role = role
        self.batch_size = batch_size
        self.max_rows = max_rows
        self.shuffle = shuffle
        self.seed = seed
        self.label_values = label_values

    def _selected_rows(self) -> np.ndarray:
        rows = self.source.rows(self.role)
        if self.shuffle:
            rows = np.random.default_rng(self.seed).permutation(rows)
        if self.max_rows is not None:
            rows = rows[: self.max_rows]
        return rows

    def _chunk_labels(self, chunk: np.ndarray) -> np.ndarray:
        raw = self.source.labels[chunk]
        return encode_labels(raw, self.label_values) if self.label_values is not None else raw

    def _chunks(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rows = self._selected_rows()
        for start in range(0, len(rows), CHUNK_ROWS):
            chunk = rows[start : start + CHUNK_ROWS]
            yield self.source.features(chunk), self._chunk_labels(chunk)

    def _prefetched(self, depth: int = 2) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Build the next chunk of features on a worker thread while the GPU trains."""
        buffer: queue.Queue = queue.Queue(maxsize=depth)
        stop = threading.Event()
        end = object()

        def work() -> None:
            try:
                for item in self._chunks():
                    while not stop.is_set():
                        try:
                            buffer.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                buffer.put(end)
            except BaseException as error:  # surface worker errors in the consumer
                buffer.put(error)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while True:
                item = buffer.get()
                if item is end:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for features, labels in self._prefetched():
            for lo in range(0, len(labels), self.batch_size):
                hi = lo + self.batch_size
                yield np.ascontiguousarray(features[lo:hi]), np.ascontiguousarray(labels[lo:hi])

    def device_batches(self, builder) -> Iterator[tuple]:
        """The same batches as `__iter__`, in the same order and with the same boundaries, but
        as (features, targets, labels): float32 and int64 tensors on the builder's device made
        there (see device_features.DeviceFeatures) and the labels as numpy. Per chunk only the
        pair indices and labels travel to the device; no feature is built on the CPU."""
        import torch

        rows = self._selected_rows()
        # One builder call makes the features of several batches (the same numbers, since every
        # value depends on its own pair only); the batches are slices of that block.
        group = max(1, GROUP_ROWS // self.batch_size) * self.batch_size
        for start in range(0, len(rows), CHUNK_ROWS):
            chunk = rows[start : start + CHUNK_ROWS]
            labels = self._chunk_labels(chunk)
            ia = torch.from_numpy(self.source.ia[chunk]).to(builder.work)
            ib = torch.from_numpy(self.source.ib[chunk]).to(builder.work)
            targets = torch.from_numpy(labels).to(builder.device)
            for first in range(0, len(chunk), group):
                features = builder(ia[first : first + group], ib[first : first + group])
                for lo in range(first, min(first + group, len(chunk)), self.batch_size):
                    hi = lo + self.batch_size
                    yield features[lo - first : hi - first], targets[lo:hi], labels[lo:hi]


def apply_clean_source(
    config: dict, dataset: str, std_dir: str | Path, variant: str | None
) -> dict:
    """Point a loaded config at the clean tables of `dataset` (mutates and returns it)."""
    std = Path(std_dir).expanduser().resolve()
    source = load_clean_source(std, dataset, variant)
    train_labels = discover_clean_labels(source)
    tag = dataset if not variant else f"{dataset}_{variant}"
    data = config["data"]
    data.update(
        source="clean",
        clean_dir=str(std),
        clean_dataset=dataset,
        clean_variant=variant,
        root=str(std / "clean"),
        dataset_tag=dataset,
        num_classes=int(len(train_labels)),
        expected_num_features=len(source.feature_names),
        split_manifest=None,
        stats_path=str(std / "clean" / f"{tag}_train_stats.npz"),
    )
    config["data"]["clean_counts"] = {role: int(len(source.rows(role))) for role in ROLES}
    return config


def describe(std: Path, dataset: str, variant: str | None = None) -> str:
    source = load_clean_source(std, dataset, variant)
    counts = {role: int(len(source.rows(role))) for role in ROLES}
    return json.dumps({"dataset": dataset, "variant": variant, **counts})
