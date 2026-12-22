"""Where the heavy folders live (data/, results/runs/); everything else stays in the checkout.

By default `data/` and `results/runs/` sit inside the project. Set MOEDDI_DATA_DIR / MOEDDI_RUNS_DIR
to put them on another disk (an RDS mount, a scratch volume, a Colab Drive folder) so the
local checkout holds only code and reference documents. See docs/STORAGE.md.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("MOEDDI_DATA_DIR") or ROOT / "data").expanduser()


def runs_dir() -> Path:
    return Path(os.environ.get("MOEDDI_RUNS_DIR") or ROOT / "results" / "runs").expanduser()


def standard_dir() -> Path:
    """Clean tables, per-drug descriptors, variants: <data>/standard."""
    return data_dir() / "standard"
