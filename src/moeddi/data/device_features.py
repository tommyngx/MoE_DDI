"""Pair features built on the training device instead of the CPU.

The clean tables store 60 numbers per drug; the 3,780 columns of a pair are copies, sums and
products of them, rounded to 3 decimals (`compute_features.pair_features`). Building them on
the CPU in float64 takes about 0.6 to 0.9 s per 16,384 pairs on one core, which is slower than
a fast GPU needs (a whole epoch of DDI2025 would wait about 30 s for features while the GPU
computes for about 8 s).

Here the same arithmetic runs on the device: the same float64 additions, multiplications and
rounding, then the cast to float32, so a batch costs a few small kernels. The result is the
same numbers as the host path. `DeviceFeatures.verify` compares the two paths on real pairs
on the actual device, and `make_feature_builder` only hands out a builder that passed; if it
did not, training falls back to the host path and says so.

Switch (the environment wins over the config):
    MOEDDI_DEVICE_FEATURES=off      always use the host path
    MOEDDI_DEVICE_FEATURES=on       use the device path, stop if it does not match the host path
    data.device_features: auto      (default) use it when it matches, else the host path
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from moeddi.data.clean_data import CleanSource
    from moeddi.data.preprocessing import TrainStatistics

ENV = "MOEDDI_DEVICE_FEATURES"
OFF = {"0", "off", "false", "no"}
ON = {"1", "on", "true", "yes"}
DECIMALS = 3  # PyBioMed rounds every value to 3 decimals (see compute_features)
VERIFY_ROWS = 2048


class DeviceFeatures:
    """Callable (drug index of a, drug index of b) -> float32 feature tensor on `device`."""

    def __init__(
        self,
        source: CleanSource,
        device: torch.device | str,
        *,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        kind, ix, iy = source.recipe
        base = int(source.drug_matrix.shape[1])
        self.device = torch.device(device)
        # The arithmetic needs float64 to round like the host path; Apple GPUs have none, so
        # there the numbers are made on the CPU (still multi-threaded) and then moved.
        self.work = torch.device("cpu") if self.device.type == "mps" else self.device
        self.base = base
        self.width = 3 * base + base * base
        self._capacity = 0  # rows the two scratch buffers hold (see _scratch)
        self._product: torch.Tensor | None = None
        self._canonical: torch.Tensor | None = None
        self.table = torch.from_numpy(
            np.ascontiguousarray(source.drug_matrix, dtype=np.float64)
        ).to(self.work)
        # The four blocks are [a | b | round(a+b) | round(a outer b)]; every output column is
        # one column of that row, so one gather puts the columns in the recipe's order.
        ix64 = ix.astype(np.int64)
        offset = np.array([0, base, 2 * base, 3 * base], dtype=np.int64)
        column = np.where(kind == 3, ix64 * base + iy.astype(np.int64), ix64) + offset[kind]
        self.columns = torch.from_numpy(column).to(self.work)
        self.mean = None if mean is None else torch.from_numpy(
            np.ascontiguousarray(mean, dtype=np.float32)).to(self.work)
        self.std = None if std is None else torch.from_numpy(
            np.ascontiguousarray(std, dtype=np.float32)).to(self.work)

    def _scratch(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The float64 products and the float32 row before the gather, kept between calls: on
        a CPU a new 7 MB block per batch costs more than the arithmetic. They are written in
        place from training and from evaluation, so they are made outside inference mode."""
        if self._product is None or rows > self._capacity:
            with torch.inference_mode(False):
                self._product = torch.empty(
                    rows, self.base, self.base, dtype=torch.float64, device=self.work
                )
                self._canonical = torch.empty(
                    rows, self.width, dtype=torch.float32, device=self.work
                )
            self._capacity = rows
        return self._product[:rows], self._canonical[:rows]

    def __call__(self, ia, ib) -> torch.Tensor:
        """A new float32 tensor (rows, columns of the recipe); the scratch buffers never leave."""
        ia = torch.as_tensor(ia, device=self.work)
        ib = torch.as_tensor(ib, device=self.work)
        da, db = self.table[ia], self.table[ib]  # (n, base) float64
        rows, base = da.shape[0], self.base
        product, canonical = self._scratch(rows)
        # [a | b | round(a+b) | round(a outer b)]: every block is cast to float32 while it is
        # copied into its place, and the products are rounded where they were written.
        canonical[:, :base] = da
        canonical[:, base : 2 * base] = db
        canonical[:, 2 * base : 3 * base] = torch.round(da + db, decimals=DECIMALS)
        torch.mul(da[:, :, None], db[:, None, :], out=product)
        product.round_(decimals=DECIMALS)
        canonical[:, 3 * base :] = product.reshape(rows, -1)
        features = canonical.index_select(1, self.columns)
        if self.mean is not None:  # same two float32 operations as TrainStatistics.normalize
            features.sub_(self.mean).div_(self.std)
        return features if self.work == self.device else features.to(self.device)

    def verify(
        self,
        source: CleanSource,
        rows: np.ndarray,
        transform: Callable[[np.ndarray], np.ndarray] = lambda values: values,
    ) -> tuple[bool, float]:
        """(identical to the host path, largest absolute difference) on the given pair rows."""
        expected = transform(source.features(rows))
        found = self(source.ia[rows], source.ib[rows]).cpu().numpy()
        if np.array_equal(expected, found):
            return True, 0.0
        return False, float(np.max(np.abs(expected.astype(np.float64) - found)))


def make_feature_builder(
    config: dict,
    device: torch.device | str,
    statistics: TrainStatistics | None = None,
    *,
    log: Callable[[str], None] = print,
) -> DeviceFeatures | None:
    """A device builder for the config's clean tables, or None to use the host path."""
    from moeddi.data.clean_data import is_clean, source_from_config

    mode = os.environ.get(ENV, "").strip().lower() or str(
        config["data"].get("device_features", "auto")
    ).strip().lower()
    if mode in OFF or not is_clean(config):
        return None
    strict = mode in ON

    def refuse(reason: str) -> None:
        if strict:
            raise RuntimeError(f"device features were required but: {reason}")
        log(f"[data] pair features stay on the host: {reason}")

    normalization = config["preprocessing"].get("normalization", "standardize")
    if normalization not in ("none", "standardize"):
        refuse(f"unknown normalization {normalization!r}")
        return None
    if normalization == "standardize" and statistics is None:
        refuse("standardization needs the training statistics")
        return None
    try:
        source = source_from_config(config)
        builder = DeviceFeatures(
            source,
            device,
            mean=statistics.mean if normalization == "standardize" else None,
            std=statistics.std if normalization == "standardize" else None,
        )
        train_rows = source.rows("train")
        sample = np.sort(np.random.default_rng(0).permutation(train_rows)[:VERIFY_ROWS])
        same, worst = builder.verify(
            source,
            sample,
            lambda values: statistics.transform(values, normalization) if statistics else values,
        )
    except Exception as error:  # a missing op or out of memory must not stop a long run
        refuse(f"{type(error).__name__}: {error}")
        return None
    if not same:
        refuse(f"the device result differs from the host result (largest difference {worst:g})")
        return None
    where = str(builder.device)
    if builder.work != builder.device:  # an Apple GPU has no float64
        where = f"{builder.work} and moved to {builder.device}"
    log(
        f"[data] pair features are built on {where} "
        f"(identical to the host path on {len(sample):,} checked pairs)"
    )
    return builder
