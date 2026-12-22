from pathlib import Path

import pytest
import yaml

from config import find_project_root, load_config, resolve_project_path

ROOT = Path(__file__).resolve().parent.parent
ALL_CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))


def test_every_shipped_config_loads_and_validates():
    assert len(ALL_CONFIGS) >= 30
    for path in ALL_CONFIGS:
        config = load_config(path)
        assert "extends" not in config
        assert Path(config["_project_root"]) == ROOT, path


def test_extends_merges_deeply_and_child_wins(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "parent.yaml").write_text(
        yaml.safe_dump({"model": {"name": "moeddi", "dropout": 0.1}, "seed": 1})
    )
    child = tmp_path / "configs" / "child.yaml"
    child.write_text(
        yaml.safe_dump({"extends": "parent.yaml", "model": {"dropout": 0.3}, "run_name": "x"})
    )
    config = load_config(child)
    assert config["model"] == {"name": "moeddi", "dropout": 0.3}
    assert config["seed"] == 1 and config["run_name"] == "x"
    assert find_project_root(child) == tmp_path


def test_circular_extends_is_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="Circular"):
        load_config(tmp_path / "a.yaml")


def test_storage_env_moves_runs_and_data(tmp_path, monkeypatch):
    config = {"_project_root": str(ROOT)}
    assert resolve_project_path(config, "results/runs/a") == ROOT / "results" / "runs" / "a"
    monkeypatch.setenv("MOEDDI_RUNS_DIR", str(tmp_path / "r"))
    monkeypatch.setenv("MOEDDI_DATA_DIR", str(tmp_path / "d"))
    assert resolve_project_path(config, "results/runs/a/b.pt") == tmp_path / "r" / "a" / "b.pt"
    assert resolve_project_path(config, "results/README.md") == ROOT / "results" / "README.md"
    assert resolve_project_path(config, "data/standard") == tmp_path / "d" / "standard"
    assert resolve_project_path(config, "configs/x.yaml") == ROOT / "configs" / "x.yaml"
