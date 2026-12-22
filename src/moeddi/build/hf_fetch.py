"""Fetch the raw datasets from Hugging Face straight onto a store, with checks.

The Hugging Face repo already holds Dataset.zip (DDI2025, DeepDDI, DDI_FDA2026), so those files
are not uploaded from a laptop. This tool downloads the zip onto the store, checks its SHA-256
against results/data/hf_sources.json, unpacks it into `<dest>/raw/<DDI2025|FDA_DDI_92|DeepDDI>`
and verifies every file's size and CRC32 against the zip. Nothing is downloaded unless --go.

Run:  python -m moeddi.build.hf_fetch --dest /Volumes/<share>/MoE_DDI/data      # plan only
      python -m moeddi.build.hf_fetch --dest ... --go                           # download + unpack
      python -m moeddi.build.hf_fetch --dest ... --zip /path/Dataset.zip --go   # use a local copy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

from moeddi.core.storage import ROOT

SOURCES = ROOT / "results" / "data" / "hf_sources.json"
SKIP_NAMES = {".DS_Store"}


def load_sources(path: Path = SOURCES) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def crc32_file(path: Path) -> int:
    value = 0
    with path.open("rb") as handle:
        while chunk := handle.read(16 << 20):
            value = zlib.crc32(chunk, value)
    return value & 0xFFFFFFFF


def target_for(name: str, mapping: dict[str, str]) -> str | None:
    """Relative path under raw/ for a zip entry, or None if the entry is not wanted."""
    if name.startswith("__MACOSX") or name.endswith("/") or Path(name).name in SKIP_NAMES:
        return None
    for prefix, folder in mapping.items():
        if prefix.endswith("/") and name.startswith(prefix):
            return f"{folder}/{name[len(prefix):]}"
        if name == prefix:
            return folder
    return None


def matches(path: Path, info: zipfile.ZipInfo) -> bool:
    return (
        path.is_file() and path.stat().st_size == info.file_size and crc32_file(path) == info.CRC
    )


def unpack(zip_path: Path, raw_dir: Path, mapping: dict[str, str]) -> int:
    """Extract wanted entries into raw_dir; reading an entry to its end checks its CRC32."""
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            relative = target_for(info.filename, mapping)
            if relative is None:
                continue
            out = raw_dir / relative
            if matches(out, info):
                count += 1  # already there and identical: leave it (also makes re-runs cheap)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, out.open("wb") as sink:
                while chunk := source.read(16 << 20):
                    sink.write(chunk)
            count += 1
    return count


def verify(zip_path: Path, raw_dir: Path, mapping: dict[str, str]) -> tuple[int, list[str]]:
    """Return (files checked, names whose size or CRC32 differs from the zip or are missing)."""
    checked, problems = 0, []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            relative = target_for(info.filename, mapping)
            if relative is None:
                continue
            checked += 1
            out = raw_dir / relative
            if not matches(out, info):
                problems.append(relative)
    return checked, problems


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # curl resumes a partial file (-C -) and fails on HTTP errors (--fail)
    subprocess.run(
        ["curl", "-L", "--fail", "-C", "-", "-A", "moeddi-fetch", "-o", str(target), url],
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dest", type=Path, required=True, help="the store's data folder")
    parser.add_argument("--zip", type=Path, help="use this local Dataset.zip, no download")
    parser.add_argument("--go", action="store_true", help="really download and unpack")
    args = parser.parse_args(argv)

    sources = load_sources()
    zip_path = args.zip or args.dest / "hf_download" / sources["file"]
    raw_dir = args.dest / "raw"
    folders = ", ".join(sorted(set(sources["zip_prefix_to_raw"].values())))
    if args.zip:
        print(f"source : local file {args.zip}")
    else:
        print(f"source : {sources['url']} ({sources['size'] / 1e9:.2f} GB)")
    print(f"zip    : {zip_path}\nunpack : {raw_dir}/{{{folders}}}")
    if not args.go:
        print("dry run only; pass --go to download and unpack")
        return 0
    if not args.zip:
        download(sources["url"], zip_path)
    digest = sha256_file(zip_path)
    if digest != sources["sha256"]:
        print(f"SHA-256 mismatch: got {digest}, expected {sources['sha256']}", file=sys.stderr)
        return 1
    print("zip sha256 ok")
    unpacked = unpack(zip_path, raw_dir, sources["zip_prefix_to_raw"])
    checked, problems = verify(zip_path, raw_dir, sources["zip_prefix_to_raw"])
    print(f"unpacked {unpacked} files; verified {checked} against the zip")
    if problems:
        print("MISMATCH:", *problems[:10], sep="\n  ", file=sys.stderr)
        return 1
    print("VERIFIED. The zip can now be removed from the store (it stays on Hugging Face).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
