"""Dump per-sample test probabilities of a checkpoint.

Needed for paired bootstrap confidence intervals, risk-coverage curves and
post-hoc calibration, none of which can be computed from a confusion matrix.
Reuses the loading and streaming code of ``engine.evaluate_checkpoint`` and
never loads a full split into memory except the final (n, classes) float16
probability array, which is ~62 MB for the 173,614-pair DDI2025 test set.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from moeddi.core.config import (
    load_config,
    resolve_project_path,
    resolve_stats_path,
    shared_stats_path,
)
from moeddi.core.storage import standard_dir
from moeddi.core.utils import select_device, set_seed
from moeddi.data.clean_data import apply_clean_source
from moeddi.data.device_features import make_feature_builder
from moeddi.data.preprocessing import TrainStatistics
from moeddi.models.networks import build_model
from moeddi.training.engine import (
    _batches,
    _forward,
    eval_batch_size,
    load_and_validate_schema,
    make_stream,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump per-sample probabilities")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", dest="data_dir")
    parser.add_argument("--clean", choices=["DDI2025", "DeepDDI_86", "FDA_DDI_92"])
    parser.add_argument("--clean-dir", default=str(standard_dir()))
    parser.add_argument("--clean-variant")
    parser.add_argument("--out", required=True, help="Output .npz path")
    parser.add_argument("--stats-path")
    parser.add_argument("--split-manifest")
    parser.add_argument("--role", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int,
                        help="rows per batch (default 512; 2,048 on a GPU)")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()

    config = load_config(args.config)
    config["data"]["batch_size"] = args.batch_size or 512
    if args.clean:
        apply_clean_source(config, args.clean, args.clean_dir, args.clean_variant)
    elif not args.data_dir:
        parser.error("give --data (CSV folder) or --clean DATASET")
    else:
        config["data"]["root"] = str(Path(args.data_dir).expanduser().resolve())
        config["data"]["stats_path"] = str(shared_stats_path(config))
    if args.split_manifest:
        manifest = Path(args.split_manifest).expanduser().resolve()
        config["data"]["split_manifest"] = str(manifest)
        config["data"]["stats_path"] = str(manifest.with_suffix(".train_stats.npz"))
    if args.stats_path:
        config["data"]["stats_path"] = str(Path(args.stats_path).expanduser().resolve())
    config["training"]["device"] = args.device

    set_seed(config["seed"])
    schema = load_and_validate_schema(config)
    statistics = TrainStatistics.load(resolve_stats_path(config), schema)
    device = select_device(args.device)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = resolve_project_path(config, checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["schema_fingerprint"] != schema.fingerprint:
        raise ValueError("Checkpoint schema does not match the dataset")
    if not np.array_equal(payload["label_values"], statistics.label_values):
        raise ValueError("Checkpoint label vocabulary does not match training statistics")
    model = build_model(config, schema).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    del payload

    stream = make_stream(
        config,
        schema,
        args.role,
        max_rows=args.max_rows,
        shuffle=False,
        seed=config["seed"],
        label_values=statistics.label_values,
        batch_size=args.batch_size or eval_batch_size(config, device),
    )
    builder = make_feature_builder(config, device, statistics)
    probabilities: list[torch.Tensor] = []
    labels_out: list[np.ndarray] = []
    normalization = config["preprocessing"].get("normalization", "standardize")
    with torch.inference_mode():
        for inputs, _, labels in _batches(stream, statistics, normalization, device, builder):
            logits = _forward(model, inputs).logits
            # float16 on the device (round to nearest even, as numpy's astype): no wait per batch
            probabilities.append(torch.softmax(logits, dim=-1).to(torch.float16))
            labels_out.append(labels.astype(np.int16))
        all_probabilities = torch.cat(probabilities, dim=0).cpu().numpy()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name and renamed: the compressed write takes seconds, and
    # scripts/run_matrix.sh reads the presence of this file as "the run is finished".
    temporary = out.with_name(f".{out.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                probabilities=all_probabilities,
                labels=np.concatenate(labels_out, axis=0),
                label_values=statistics.label_values,
                # training rows per class: the head / medium / tail groups of the summary
                train_counts=np.asarray(statistics.class_counts, dtype=np.int64),
            )
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"saved {out} ({sum(len(x) for x in labels_out)} rows)")


if __name__ == "__main__":
    main()
