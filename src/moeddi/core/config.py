from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from moeddi.core.storage import CONFIG_DIR, find_root

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 2026,
    "run_name": "moeddi",
    "data": {
        "root": "Dataset",
        "train_files": ["train_extracted.csv"],
        "validation_files": ["validation_extracted.csv"],
        "test_files": ["test_extracted.csv"],
        "target_column": "class",
        "expected_num_features": 3780,
        "num_classes": 178,
        "block_size_mb": 64,
        "batch_size": 256,
        "stats_path": "train_stats.npz",
        "split_manifest": None,
    },
    "preprocessing": {
        "max_rows": None,
        "min_std": 1e-6,
        "normalization": "standardize",
    },
    "model": {"name": "moeddi"},
    "loss": {
        "name": "focal",
        "gamma": 2.0,
        "class_weighting": "none",
        "effective_beta": 0.9999,
        "label_smoothing": 0.0,
        "moe_auxiliary_weight": 0.0,
        "global_auxiliary_weight": 0.0,
        "moe_balance_weight": 0.01,
        "router_z_weight": 0.001,
    },
    "training": {
        "epochs": 50,
        "max_rows": None,
        "max_steps_per_epoch": None,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "pretrained_checkpoint": None,
        "tddi_pretrained_checkpoint": None,
        "freeze_tddi_epochs": 0,
        "tddi_backbone_lr_multiplier": 1.0,
        "gradient_clip_norm": 1.0,
        "gradient_accumulation_steps": 1,
        "mixed_precision": True,
        "cosine_t_max": None,
        "early_stopping_patience": 8,
        "selection_metric": "macro_f1",
        "device": "auto",
        "run_dir": "results/runs/moeddi",
    },
    "evaluation": {
        "max_rows": None,
        "top_k": [1, 3, 5],
        "calibration_bins": 15,
        "confidence_thresholds": None,
        # Evaluation is streaming.  Retain only a bounded, class-stratified
        # descriptor sample for the optional t-SNE diagnostic.
        "tsne_max_samples_per_class": 300,
    },
}


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_yaml_with_extends(path: Path, chain: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read a YAML file; `extends: <path or list>` (relative to the file) is merged first."""
    path = path.resolve()
    if path in chain:
        raise ValueError(f"Circular config 'extends': {' -> '.join(map(str, (*chain, path)))}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    parents = raw.pop("extends", None) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = _deep_merge(merged, _read_yaml_with_extends(path.parent / parent, (*chain, path)))
    return _deep_merge(merged, raw)


def find_project_root(path: Path) -> Path:
    """Nearest folder above `path` holding pyproject.toml (configs may sit in sub-folders)."""
    return find_root(path)


def resolve_config_path(value: str | Path) -> Path:
    """Accept a file path or a short name: `moeddi`, `models/moeddi`, `looped_k4.yaml`.

    Short names are looked up under moeddi/configs/ (file names there are unique)."""
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    rel = path if path.suffix in (".yaml", ".yml") else path.with_name(path.name + ".yaml")
    if (CONFIG_DIR / rel).is_file():
        return (CONFIG_DIR / rel).resolve()
    hits = [
        hit
        for hit in CONFIG_DIR.rglob(rel.name)
        if hit.relative_to(CONFIG_DIR).as_posix().endswith(rel.as_posix())
    ]
    if len(hits) == 1:
        return hits[0].resolve()
    if hits:
        raise ValueError(f"Config name {str(value)!r} is ambiguous: {sorted(map(str, hits))}")
    known = sorted(p.stem for p in CONFIG_DIR.rglob("*.yaml"))
    raise FileNotFoundError(f"No config {str(value)!r}. Names in {CONFIG_DIR}: {', '.join(known)}")


def load_config(path: str | Path) -> dict[str, Any]:
    path = resolve_config_path(path)
    config = _deep_merge(DEFAULT_CONFIG, _read_yaml_with_extends(path))
    config["_config_path"] = str(path)
    config["_project_root"] = str(find_project_root(path))
    validate_config(config)
    return config


def resolve_dataset_tag(config: dict[str, Any]) -> str:
    """Return a clean dataset folder tag (e.g. DDI2025, DeepDDI, etc.) for file naming."""
    if config.get("data", {}).get("dataset_tag"):
        return str(config["data"]["dataset_tag"])
    if config.get("data", {}).get("dataset_name"):
        return str(config["data"]["dataset_name"])
    root_str = config.get("data", {}).get("root", "Dataset")
    data_path = Path(root_str).expanduser()
    name = data_path.name
    if (
        name.lower() in {"data", "dataset"}
        and data_path.parent.name
        and data_path.parent.name.lower() not in {"data", "dataset", "code", "projects"}
    ):
        name = data_path.parent.name
    return name if name else "dataset"


# Heavy folders may live outside the checkout (RDS mount, scratch disk, ...):
#   MOEDDI_DATA_DIR replaces the project's data/, MOEDDI_RUNS_DIR replaces results/runs/.
STORAGE_ENV = {("data",): "MOEDDI_DATA_DIR", ("results", "runs"): "MOEDDI_RUNS_DIR"}


def resolve_project_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    for prefix, variable in STORAGE_ENV.items():
        if path.parts[: len(prefix)] == prefix:
            override = os.environ.get(variable)
            if override:
                return Path(override).expanduser().joinpath(*path.parts[len(prefix):])
    return Path(config["_project_root"]) / path


def shared_stats_path(config: dict[str, Any]) -> Path:
    """Return the train_stats.npz path directly inside the data directory."""
    data_root = resolve_project_path(config, config["data"]["root"])
    return data_root / "train_stats.npz"


def resolve_stats_path(config: dict[str, Any]) -> Path:
    """Resolve a configured statistics cache consistently for train and evaluation.

    A bare filename is relative to the dataset directory, matching the CLI's
    documented ``<data>/train_stats.npz`` default. Relative paths containing a
    directory are project-relative, while absolute paths are preserved.
    """
    path = Path(config["data"].get("stats_path", "train_stats.npz"))
    if path.is_absolute():
        return path
    if path.parent == Path("."):
        return resolve_project_path(config, config["data"]["root"]) / path
    return resolve_project_path(config, path)


def split_paths(config: dict[str, Any], role: str) -> list[Path]:
    key = {"train": "train_files", "validation": "validation_files", "test": "test_files"}[role]
    data_root = resolve_project_path(config, config["data"]["root"])
    paths = [data_root / item for item in config["data"][key]]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {role} data file(s): {missing}")
    return paths


def validate_config(config: dict[str, Any]) -> None:
    if config["data"]["num_classes"] < 2:
        raise ValueError("data.num_classes must be at least 2")
    if config["data"]["batch_size"] < 1:
        raise ValueError("data.batch_size must be positive")
    if config["model"]["name"] not in {
        "linear",
        "mlp",
        "tddi_mlp",
        "moeddi",
        "looped_moe",
        "residual_mlp",
        "bishop",
    }:
        raise ValueError(f"Unsupported model.name: {config['model']['name']}")
    if config["model"]["name"] == "looped_moe":
        model = config["model"]
        if model.get("model_dim", 128) % model.get("num_heads", 4):
            raise ValueError("looped_moe model_dim must be divisible by num_heads")
    if config["model"]["name"] == "bishop":
        model = config["model"]
        if model.get("model_dim", 128) % model.get("num_heads", 4):
            raise ValueError("bishop model_dim must be divisible by num_heads")
        if (
            model.get("decoder_layers", model.get("encoder_layers", 2) + 1)
            > model.get("encoder_layers", 2) + 1
        ):
            raise ValueError("bishop decoder_layers cannot exceed encoder_layers + 1")
    if config["loss"]["name"] not in {"cross_entropy", "focal"}:
        raise ValueError(f"Unsupported loss.name: {config['loss']['name']}")
    if config["loss"]["class_weighting"] not in {
        "none",
        "inverse",
        "inverse_sqrt",
        "effective_number",
    }:
        raise ValueError("Unsupported loss.class_weighting")
    if config["preprocessing"].get("normalization", "standardize") not in {
        "none",
        "standardize",
    }:
        raise ValueError("preprocessing.normalization must be 'none' or 'standardize'")
    cosine_t_max = config["training"].get("cosine_t_max")
    if cosine_t_max is not None and cosine_t_max < 1:
        raise ValueError("training.cosine_t_max must be positive or null")
    if config["training"].get("freeze_tddi_epochs", 0) < 0:
        raise ValueError("training.freeze_tddi_epochs must not be negative")
    if config["training"].get("tddi_backbone_lr_multiplier", 1.0) <= 0:
        raise ValueError("training.tddi_backbone_lr_multiplier must be positive")
    ratios = config.get("split", {}).get("ratios")
    if ratios is not None and abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("split.ratios must sum to 1")
