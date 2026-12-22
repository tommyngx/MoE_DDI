"""Where the heavy folders live (data/, results/runs/); everything else stays in the checkout.

By default `data/` and `results/runs/` sit inside the project. Set MOEDDI_DATA_DIR / MOEDDI_RUNS_DIR
to put them on another disk (an RDS mount, a scratch volume, a Colab Drive folder) so the
local checkout holds only code and reference documents. See docs/STORAGE.md.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent  # .../moeddi
CONFIG_DIR = PACKAGE_DIR / "configs"


def find_root(start: Path) -> Path:
    """Project root = nearest folder above `start` with pyproject.toml (a checkout or editable
    install). Without one (installed wheel): $MOEDDI_HOME, else the current folder."""
    for folder in start.resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    return Path(os.environ.get("MOEDDI_HOME") or Path.cwd()).expanduser().resolve()


ROOT = find_root(PACKAGE_DIR)


def data_dir() -> Path:
    return Path(os.environ.get("MOEDDI_DATA_DIR") or ROOT / "data").expanduser()


def runs_dir() -> Path:
    return Path(os.environ.get("MOEDDI_RUNS_DIR") or ROOT / "results" / "runs").expanduser()


def standard_dir() -> Path:
    """Clean tables, per-drug descriptors, variants: <data>/standard."""
    return data_dir() / "standard"
