"""One short training run must not depend on how it is fed or saved.

The device feature path, the queued metrics and the device-side loss sums are speed changes:
a run with the features built on the host and a run with them built on the device (here both
on the CPU) have to give the same history and the same weights, bit for bit.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from moeddi.build.compute_features import BASE_NAMES
from moeddi.core.config import load_config
from moeddi.data.clean_data import apply_clean_source
from moeddi.data.device_features import ENV
from moeddi.training import engine

DATASET = "DDI2025"  # the name train.py accepts for --clean; the tables are made up


def _tables(root):
    rng = np.random.default_rng(0)
    clean = root / "clean"
    clean.mkdir(parents=True)
    drugs = 30
    ids = [f"DB{i:03d}" for i in range(drugs)]
    table = pd.DataFrame(np.round(rng.normal(size=(drugs, len(BASE_NAMES))) * 20, 3),
                         columns=list(BASE_NAMES))
    table.insert(0, "id", ids)
    table.insert(0, "dataset", DATASET)
    table.to_parquet(root / "drug_descriptors.parquet")
    a = rng.integers(0, drugs, 700)
    b = (a + rng.integers(1, drugs, 700)) % drugs
    label = (a + b) % 5  # learnable from the drug pair
    split = np.array(["train"] * 450 + ["validation"] * 125 + ["test"] * 125, dtype=object)
    pd.DataFrame({"id_a": np.array(ids)[a], "id_b": np.array(ids)[b], "label": label,
                  "split": split}).to_parquet(clean / f"pairs_{DATASET}.parquet")
    names = (list(BASE_NAMES[:12]) + [f"{n}ex" for n in BASE_NAMES[:12]]
             + [f"{n}+{n}" for n in BASE_NAMES[:12]]
             + [f"{x}*{y}" for x in BASE_NAMES[:6] for y in BASE_NAMES[6:12]])
    (root / "feature_names.txt").write_text("\n".join(names) + "\n")


def _config(root, run_dir, normalization="none", **training):
    config = load_config("tddi")
    apply_clean_source(config, DATASET, root, None)
    config["preprocessing"]["normalization"] = normalization
    config["model"]["hidden_multipliers"] = [1]
    config["data"]["batch_size"] = 32
    config["training"].update({"epochs": 3, "device": "cpu", "run_dir": str(run_dir), **training})
    config["training"]["early_stopping_patience"] = 10
    return config


def _history(run_dir):
    import yaml

    records = yaml.safe_load((run_dir / f"info_{DATASET}" / "history.yaml").read_text())
    for record in records:
        record.pop("elapsed_seconds")
    return records


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    root = tmp_path_factory.mktemp("std")
    _tables(root)
    return root


@pytest.mark.parametrize("normalization", ["none", "standardize"])
def test_host_and_device_feature_paths_train_identically(
    tables, tmp_path, monkeypatch, normalization
):
    results = {}
    for mode in ("off", "on"):
        monkeypatch.setenv(ENV, mode)
        run_dir = tmp_path / mode
        best = engine.train(_config(tables, run_dir, normalization))
        results[mode] = (_history(run_dir), torch.load(best, weights_only=False))
    (host_history, host), (device_history, device) = results["off"], results["on"]
    assert host_history == device_history  # every loss, metric and confidence stratum
    assert host["epoch"] == device["epoch"]
    for name, value in host["model_state"].items():
        assert torch.equal(value, device["model_state"][name]), name


def test_checkpoints_leave_out_the_optimizer_unless_asked(tables, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "off")
    lean = torch.load(engine.train(_config(tables, tmp_path / "lean", epochs=1)),
                      weights_only=False)
    assert "optimizer_state" not in lean and "model_state" in lean
    full = torch.load(
        engine.train(_config(tables, tmp_path / "full", epochs=1, save_optimizer_state=True)),
        weights_only=False,
    )
    assert "optimizer_state" in full


def test_prepare_only_makes_the_statistics_and_trains_nothing(tables, tmp_path, monkeypatch):
    import sys

    from moeddi.training import train as train_cli

    stats = tables / "clean" / f"{DATASET}_train_stats.npz"
    stats.unlink(missing_ok=True)
    monkeypatch.setattr(sys, "argv", ["train", "--config", "tddi", "--clean", DATASET,
                                      "--clean-dir", str(tables), "--prepare-only",
                                      "--run-dir", str(tmp_path / "never")])
    train_cli.main()
    assert stats.is_file() and not (tmp_path / "never").exists()
    assert not list(stats.parent.glob("*.tmp.npz"))  # written through a temporary name


def test_figure_is_drawn_every_few_epochs_and_at_the_end(tables, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "off")
    drawn = []
    monkeypatch.setattr(engine, "plot_training_history",
                        lambda history, run_dir, *, epoch, **kwargs: drawn.append(epoch))
    engine.train(_config(tables, tmp_path / "plots", epochs=7, plot_every_epochs=3))
    assert drawn == [3, 6, 7]
    drawn.clear()
    engine.train(_config(tables, tmp_path / "plots1", epochs=2, plot_every_epochs=1))
    assert drawn == [1, 2]


def test_optimizer_factory_falls_back_when_fused_is_refused(monkeypatch):
    model = torch.nn.Linear(3, 2)
    config = {"learning_rate": 1e-3, "weight_decay": 0.01}
    # on the CPU the default optimizer is returned and the generator is not used up
    optimizer = engine.make_optimizer(model.parameters(), config, torch.device("cpu"))
    assert len(optimizer.param_groups[0]["params"]) == 2
    # a CUDA device whose fused AdamW raises: fall back to the default one, same parameters
    real = torch.optim.AdamW

    def fused_refused(parameters, **options):
        if options.get("fused"):
            list(parameters)  # the failing constructor has already consumed a generator
            raise RuntimeError("fused needs CUDA tensors")
        return real(parameters, **options)

    monkeypatch.setattr(torch.optim, "AdamW", fused_refused)
    optimizer = engine.make_optimizer(model.parameters(), config, torch.device("cuda"))
    assert len(optimizer.param_groups[0]["params"]) == 2
    off = engine.make_optimizer(model.parameters(), {**config, "fused_optimizer": False},
                                torch.device("cuda"))
    assert len(off.param_groups[0]["params"]) == 2


def test_predictions_are_dumped_whole_or_not_at_all(tables, tmp_path, monkeypatch):
    import sys

    from moeddi.core.config import CONFIG_DIR
    from moeddi.training import dump_predictions

    run_dir = tmp_path / "run"
    best = engine.train(_config(tables, run_dir))
    config_file = tmp_path / "toy.yaml"
    config_file.write_text(
        f"extends: {CONFIG_DIR / 'models' / 'tddi.yaml'}\nmodel:\n  hidden_multipliers: [1]\n"
    )
    out = run_dir / "test_predictions.npz"
    out.write_bytes(b"cut off by a stop")  # what a killed run used to leave behind
    monkeypatch.setattr(sys, "argv", ["dump", "--config", str(config_file), "--checkpoint",
                                      str(best), "--clean", DATASET, "--clean-dir", str(tables),
                                      "--out", str(out), "--device", "cpu"])
    dump_predictions.main()
    assert [path.name for path in run_dir.glob(".*")] == []  # no temporary file is left
    dumped = np.load(out)
    # the same numbers as a plain forward pass over the host features, as float16
    config = _config(tables, tmp_path / "unused")
    schema = engine.load_and_validate_schema(config)
    model = engine.build_model(config, schema)
    model.load_state_dict(torch.load(best, weights_only=False)["model_state"])
    model.eval()
    stream = engine.make_stream(config, schema, "test", max_rows=None, shuffle=False, seed=0,
                                label_values=dumped["label_values"], batch_size=512)
    with torch.inference_mode():
        expected = [(torch.softmax(model(torch.from_numpy(features)), dim=-1).numpy(), labels)
                    for features, labels in stream]
    assert np.array_equal(dumped["probabilities"],
                          np.concatenate([p for p, _ in expected]).astype(np.float16))
    assert np.array_equal(dumped["labels"], np.concatenate([y for _, y in expected]))
    assert dumped["probabilities"].dtype == np.float16 and len(dumped["labels"]) == 125


def test_backbone_only_control_starts_as_its_tddi_and_trains_one_group(tables, tmp_path):
    parent = engine.train(_config(tables, tmp_path / "tddi"))
    parent_validation = torch.load(parent, weights_only=False)["validation"]
    config = load_config("backbone_only")
    apply_clean_source(config, DATASET, tables, None)
    config["model"]["tddi_hidden_multipliers"] = [1]
    config["data"]["batch_size"] = 32
    config["training"].update({"epochs": 2, "device": "cpu", "run_dir": str(tmp_path / "more"),
                               "tddi_pretrained_checkpoint": str(parent)})
    best = engine.train(config)
    history = _history(tmp_path / "more")
    assert [record["epoch"] for record in history] == [0, 1, 2]
    # epoch 0 is the imported T-DDI, number for number
    for key in ("accuracy", "macro_f1", "loss"):
        assert history[0]["validation"][key] == parent_validation[key]
    assert history[1]["learning_rate_2nd"] is None  # one group: the T-DDI path at lr x 0.2
    assert history[1]["learning_rate"] == pytest.approx(config["training"]["learning_rate"] * 0.2)
    assert history[1]["train_moe_auxiliary_loss"] == 0.0
    state = torch.load(best, weights_only=False)["model_state"]
    assert all(name.startswith(("tddi_backbone.", "tddi_classifier.")) for name in state)
    config["training"].update({"freeze_tddi_epochs": 2, "run_dir": str(tmp_path / "frozen")})
    with pytest.raises(ValueError, match="nothing to train"):
        engine.train(config)


def test_selection_metric_can_be_set_for_a_whole_benchmark(tables, tmp_path, monkeypatch):
    import sys

    import yaml

    from moeddi.training import train as train_cli

    assert load_config("tddi")["training"]["selection_metric"] == "accuracy"  # the release
    run_dir = tmp_path / "picked"
    monkeypatch.setattr(sys, "argv", ["train", "--config", "tddi", "--clean", DATASET,
                                      "--clean-dir", str(tables), "--run-dir", str(run_dir),
                                      "--epochs", "1", "--device", "cpu", "--max-steps-per-epoch",
                                      "2", "--selection-metric", "macro_f1"])
    train_cli.main()
    resolved = yaml.safe_load((run_dir / f"info_{DATASET}" / "resolved_config.yaml").read_text())
    assert resolved["training"]["selection_metric"] == "macro_f1"
