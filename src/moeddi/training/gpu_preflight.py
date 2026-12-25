"""Check a GPU machine is ready, then time each config to plan the epoch budget.

1. Environment: torch, CUDA device, memory.
2. Data: files present, leak check passes, features finite and deterministic.
3. Timing (per config, real batches): data-build time, train-step time, peak GPU memory,
   forward-only evaluation throughput; extrapolated minutes per epoch and total hours.

Run (GPU):  python -m moeddi.training.gpu_preflight --clean DDI2025 --std /content/std \
              --configs tddi moeddi --out results/gpu_timing.json
Nothing here trains a model to convergence; it only measures speed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from moeddi.build.make_standard_splits import PRIORITY, check_clean, load_clean
from moeddi.core.config import load_config
from moeddi.core.storage import standard_dir
from moeddi.core.utils import select_device
from moeddi.data.clean_data import (
    CHUNK_ROWS,
    CleanBatchStream,
    apply_clean_source,
    clean_schema,
    discover_clean_labels,
    load_clean_source,
)
from moeddi.data.device_features import make_feature_builder
from moeddi.models.losses import build_loss
from moeddi.models.networks import build_model, count_parameters
from moeddi.training.engine import _batches, _forward, eval_batch_size, make_optimizer


def environment(device: torch.device) -> dict:
    info = {"torch": torch.__version__, "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 2**30, 1),
                    fp16_autocast=True)
    return info


def wait_for_device(device: torch.device) -> None:
    """Block until the device has done what it was sent (the timers below need it)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def check_data(std: Path, dataset: str) -> dict:
    required = ["feature_names.txt", "drug_descriptors.parquet", f"clean/pairs_{dataset}.parquet"]
    missing = [name for name in required if not (std / name).is_file()]
    if missing:
        raise SystemExit(f"missing data files in {std}: {missing}")
    present = [name for name in PRIORITY if (std / "clean" / f"pairs_{name}.parquet").is_file()]
    checks = check_clean({name: load_clean(std, name) for name in present})
    if not checks["ok"]:
        raise SystemExit(f"LEAK CHECK FAILED: {json.dumps(checks)[:400]}")
    source = load_clean_source(std, dataset)
    rows = source.rows("train")[:512]
    first, second = source.features(rows), source.features(rows)
    if not np.isfinite(first).all() or not np.array_equal(first, second):
        raise SystemExit("feature building is non-finite or non-deterministic")
    return {
        "leak_check": "ok",
        "rows": {role: int(len(source.rows(role))) for role in ("train", "validation", "test")},
        "classes_in_train": int(len(discover_clean_labels(source))),
    }


def time_config(path: Path, dataset: str, std: Path, variant: str | None, device: torch.device,
                steps: int, batch_size: int) -> dict:
    config = load_config(path)
    apply_clean_source(config, dataset, std, variant)
    config["data"]["batch_size"] = batch_size
    schema = clean_schema(config)
    source = load_clean_source(std, dataset, variant)
    label_values = discover_clean_labels(source)
    counts = np.bincount(
        np.searchsorted(label_values, source.labels[source.rows("train")]),
        minlength=len(label_values),
    )
    model = build_model(config, schema).to(device)
    criterion = build_loss(config, counts, device)
    config["training"]["learning_rate"], config["training"]["weight_decay"] = 1e-5, 0.01
    optimizer = make_optimizer(model.parameters(), config["training"], device)
    # the same feature path as a training run: built on the device when it matches the host
    builder = make_feature_builder(config, device)
    host_rows = source.rows("train")[:CHUNK_ROWS]
    t0 = time.perf_counter()
    source.features(host_rows)
    host_ms = (time.perf_counter() - t0) * 1000 * CHUNK_ROWS / max(len(host_rows), 1)
    plain = SimpleNamespace(transform=lambda features, mode: features)
    use_amp = bool(config["training"].get("mixed_precision", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stream = CleanBatchStream(source, "train", batch_size=batch_size, shuffle=True, seed=0,
                              label_values=label_values)
    wait = compute = 0.0
    done = 0
    iterator = _batches(stream, plain, "none", device, builder)
    model.train()
    for index in range(steps + 3):  # 3 warm-up steps are not timed
        t0 = time.perf_counter()
        try:
            inputs, targets, _ = next(iterator)
        except StopIteration:
            break
        t1 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = _forward(model, inputs)
            loss = criterion(output.logits, targets) + 0.01 * output.balance_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        wait_for_device(device)
        t2 = time.perf_counter()
        if index >= 3:
            wait += t1 - t0
            compute += t2 - t1
            done += 1
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    # forward-only throughput (validation/test pass)
    eval_rows = 0
    model.eval()
    t0 = time.perf_counter()
    evaluation = CleanBatchStream(source, "validation", batch_size=eval_batch_size(config, device),
                                  max_rows=8192, label_values=label_values)
    with torch.inference_mode():
        for inputs, _, labels in _batches(evaluation, plain, "none", device, builder):
            _forward(model, inputs)
            eval_rows += len(labels)
    wait_for_device(device)
    eval_rate = eval_rows / max(time.perf_counter() - t0, 1e-9)
    step = (wait + compute) / max(done, 1)
    train_rows = len(source.rows("train"))
    valid_rows = len(source.rows("validation"))
    epoch_min = (math.ceil(train_rows / batch_size) * step + valid_rows / eval_rate) / 60
    return {
        "config": path.name,
        "params": count_parameters(model)["total"],
        "amp": use_amp,
        "step_ms_total": round(step * 1000, 1),
        "step_ms_waiting_for_data": round(wait / max(done, 1) * 1000, 1),
        "features_built_on": "host" if builder is None else str(builder.work),
        "host_ms_per_16384_pairs": round(host_ms),
        "peak_gpu_gb": None if peak is None else round(peak, 2),
        "eval_rows_per_s": round(eval_rate),
        "epoch_minutes_estimate": round(epoch_min, 1),
        "data_bound": wait > 0.3 * (wait + compute),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", default="DDI2025", choices=list(PRIORITY))
    parser.add_argument("--std", default=standard_dir(), type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs-grid", default="20,40,60,100,200")
    parser.add_argument("--runs-per-config", type=int, default=3, help="seeds")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = select_device(args.device)
    report = {"environment": environment(device), "data": check_data(args.std, args.clean)}
    print(json.dumps(report, indent=1), flush=True)
    rows = []
    for path in args.configs:
        row = time_config(path, args.clean, args.std, args.variant, device, args.steps,
                          args.batch_size)
        rows.append(row)
        print(json.dumps(row), flush=True)
    grid = [int(item) for item in args.epochs_grid.split(",")]
    total_min = sum(row["epoch_minutes_estimate"] for row in rows) * args.runs_per_config
    report["timing"] = rows
    report["planning"] = {
        "assumption": "every epoch runs (early stopping would shorten this); "
                      "one run = train epochs + one validation pass per epoch",
        "hours_for_all_listed_configs_x_seeds": {
            str(epochs): round(total_min * epochs / 60, 1) for epochs in grid
        },
    }
    print(json.dumps(report["planning"], indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
