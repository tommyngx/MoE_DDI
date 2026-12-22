"""Parameters and cost of each configuration: total, active-if-sparse, FLOPs, latency.

"Active" is analytical: a sparse MoE would run only the top-k experts per sample, so
active = total - (num_experts - k) * mean expert size. The CODE STILL RUNS ALL EXPERTS
(no sparse kernel), so measured latency is that of the dense-compute implementation and
must not be reported as a sparse speed-up.

Run:  python -m moeddi.analysis.measure_efficiency moeddi tddi residual_mlp   # short config names
      python -m moeddi.analysis.measure_efficiency src/moeddi/configs/models/*.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from moeddi.core.config import load_config
from moeddi.core.storage import standard_dir
from moeddi.data.clean_data import apply_clean_source, clean_schema
from moeddi.models.networks import build_model, count_parameters


def active_parameters(model: torch.nn.Module, total: int) -> int:
    experts = getattr(model, "experts", None)
    top_k = getattr(model, "router_top_k", None)
    if experts is None or top_k is None or not isinstance(experts, torch.nn.ModuleDict):
        return total
    sizes = [sum(p.numel() for p in expert.parameters()) for expert in experts.values()]
    if top_k >= len(sizes):
        return total
    return int(total - sum(sizes) + top_k * sum(sizes) / len(sizes))


def measure(config_path: Path, dataset: str, std: Path, batch: int, repeats: int) -> dict:
    config = apply_clean_source(load_config(config_path), dataset, std, None)
    schema = clean_schema(config)
    model = build_model(config, schema).eval()
    total = count_parameters(model)["total"]
    active = active_parameters(model, total)
    x = torch.randn(batch, schema.num_features)
    with torch.inference_mode():
        model(x)
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
        ms = (time.perf_counter() - start) / repeats * 1000
    return {
        "config": config_path.name,
        "model": config["model"]["name"],
        "total_params": total,
        "active_params_if_sparse": active,
        "approx_forward_flops_dense_compute": 2 * total,
        "approx_forward_flops_if_sparse": 2 * active,
        "cpu_latency_ms_per_batch_dense_compute": round(ms, 1),
        "batch": batch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--dataset", default="DDI2025")
    parser.add_argument("--clean-dir", default=standard_dir(), type=Path)
    parser.add_argument("--batch", default=64, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [measure(c, args.dataset, args.clean_dir, args.batch, args.repeats)
            for c in args.configs]
    text = json.dumps(rows, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
