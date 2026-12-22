import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _lines(path: Path) -> set[str]:
    out = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            out.add(line)
    return out


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_requirements_match_pyproject_dependencies():
    assert _lines(ROOT / "requirements.txt") == set(_pyproject()["dependencies"])


def test_dev_requirements_cover_pyproject_dev_and_scaffold_extras():
    extras = _pyproject()["optional-dependencies"]
    wanted = set(extras["dev"]) | set(extras["scaffold"])
    assert wanted <= _lines(ROOT / "requirements-dev.txt")
