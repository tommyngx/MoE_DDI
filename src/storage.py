"""Where the heavy folders live (data, runs/weights); everything else stays in the checkout.

By default `data/` and `runs/` sit inside the project. Set MOEDDI_DATA_DIR / MOEDDI_RUNS_DIR
to put them on another disk (an RDS mount, a scratch volume, a Colab Drive folder) so the
local checkout holds only code and reference documents. See docs/STORAGE.md.
"""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("MOEDDI_DATA_DIR") or "data").expanduser()


def runs_dir() -> Path:
    return Path(os.environ.get("MOEDDI_RUNS_DIR") or "runs").expanduser()


def standard_dir() -> Path:
    """Clean tables, per-drug descriptors, variants: <data>/standard."""
    return data_dir() / "standard"
