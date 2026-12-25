from __future__ import annotations

import argparse
import json
from pathlib import Path

from moeddi.core.config import (
    load_config,
    resolve_dataset_tag,
    resolve_project_path,
    shared_stats_path,
)
from moeddi.core.storage import standard_dir
from moeddi.data.clean_data import apply_clean_source
from moeddi.training.engine import (
    load_and_validate_schema,
    prepare_statistics,
    resolve_run_dir,
    train,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MoEDDI or a configured baseline")
    parser.add_argument("--config", default="moeddi")
    parser.add_argument(
        "--data",
        "--input-dir",
        dest="data_dir",
        help="Folder containing the three split CSV files",
    )
    parser.add_argument(
        "--clean",
        metavar="DATASET",
        choices=["DDI2025", "DeepDDI_86", "FDA_DDI_92"],
        help="Train on the clean leak-free tables (data/standard/clean) instead of CSV files",
    )
    parser.add_argument("--clean-dir", default=str(standard_dir()))
    parser.add_argument("--clean-variant", help="e.g. unseen_drug_one_s2026")
    parser.add_argument("--train-file", help="Training CSV filename inside input-dir")
    parser.add_argument("--validation-file", help="Validation CSV filename inside input-dir")
    parser.add_argument("--test-file", help="Test CSV filename inside input-dir")
    parser.add_argument("--run-dir", help="Output folder for checkpoints, info, and plots")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--stats-path",
        help="Custom reusable preprocessing cache (default: <data>/train_stats.npz)",
    )
    parser.add_argument(
        "--model",
        choices=[
            "moeddi",
            "looped_moe",
            "residual_mlp",
            "tddi_mlp",
            "mlp",
            "linear",
            "bishop",
        ],
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument(
        "--pretrain",
        "--pretrained-checkpoint",
        dest="pretrained_checkpoint",
        help=(
            "Checkpoint whose model weights are loaded before training. "
            "Optimizer and scheduler start fresh."
        ),
    )
    parser.add_argument(
        "--tddi-pretrain",
        dest="tddi_pretrained_checkpoint",
        help="Initialize the hybrid MoE global path from one corrected T-DDI checkpoint",
    )
    parser.add_argument("--freeze-tddi-epochs", type=int)
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "macro_f1"],
        help="validation metric that picks the checkpoint (replaces the config's; a benchmark "
        "must use the same one for every model: scripts/run_matrix.sh passes macro_f1)",
    )
    parser.add_argument("--tddi-backbone-lr-multiplier", type=float)
    parser.add_argument("--router-top-k", type=int, help="Top-K experts to select in MoE router")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--max-eval-rows", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int)
    parser.add_argument("--force-stats", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="only make (or find) the statistics file of the data, then stop; runs that start "
        "together on one GPU would each make it",
    )
    parser.add_argument(
        "--split-manifest",
        help="Split manifest (.npz from `moeddi make-split`); statistics are then computed "
        "from the manifest's train rows only and cached next to the manifest",
    )
    return parser


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    if args.clean:
        config = apply_clean_source(config, args.clean, args.clean_dir, args.clean_variant)
    configured_stats_path = resolve_project_path(config, config["data"]["stats_path"])
    if args.data_dir:
        config["data"]["root"] = str(Path(args.data_dir).expanduser().resolve())
    if args.train_file:
        config["data"]["train_files"] = [args.train_file]
    if args.validation_file:
        config["data"]["validation_files"] = [args.validation_file]
    if args.test_file:
        config["data"]["test_files"] = [args.test_file]
    if args.run_name:
        config["run_name"] = args.run_name
    if args.run_dir:
        config["training"]["run_dir"] = args.run_dir
    elif args.run_name:
        config["training"]["run_dir"] = f"results/runs/{args.run_name}"

    scalar_overrides = {
        ("data", "batch_size"): args.batch_size,
        ("model", "router_top_k"): args.router_top_k,
        ("training", "epochs"): args.epochs,
        ("training", "learning_rate"): args.learning_rate,
        ("training", "weight_decay"): args.weight_decay,
        ("training", "pretrained_checkpoint"): args.pretrained_checkpoint,
        ("training", "tddi_pretrained_checkpoint"): args.tddi_pretrained_checkpoint,
        ("training", "freeze_tddi_epochs"): args.freeze_tddi_epochs,
        ("training", "selection_metric"): args.selection_metric,
        (
            "training",
            "tddi_backbone_lr_multiplier",
        ): args.tddi_backbone_lr_multiplier,
        ("training", "device"): args.device,
        ("training", "max_rows"): args.max_train_rows,
        ("training", "max_steps_per_epoch"): args.max_steps_per_epoch,
        ("evaluation", "max_rows"): args.max_eval_rows,
    }
    for (section, key), value in scalar_overrides.items():
        if value is not None:
            config[section][key] = value
    if args.seed is not None:
        config["seed"] = args.seed
    if args.model is not None:
        config["model"]["name"] = args.model

    run_dir = resolve_run_dir(config)
    config["training"]["run_dir"] = str(run_dir)
    if args.stats_path:
        config["data"]["stats_path"] = str(Path(args.stats_path).expanduser().resolve())
    elif args.data_dir:
        config["data"]["stats_path"] = str(shared_stats_path(config))
    if args.split_manifest:
        manifest = Path(args.split_manifest).expanduser().resolve()
        config["data"]["split_manifest"] = str(manifest)
        if not args.stats_path:
            # Never reuse the dataset-level statistics of the original random split.
            config["data"]["stats_path"] = str(manifest.with_suffix(".train_stats.npz"))
    if not args.stats_path:
        config["data"]["stats_fallback_paths"] = list(
            dict.fromkeys(
                [
                    str(run_dir / "info" / "train_stats.npz"),
                    str(configured_stats_path),
                ]
            )
        )
    return config


def main() -> None:
    args = build_parser().parse_args()
    config = apply_overrides(load_config(args.config), args)
    if args.prepare_only:
        schema = load_and_validate_schema(config)
        print(prepare_statistics(config, schema, force=args.force_stats))
        return
    if args.force_stats:
        schema = load_and_validate_schema(config)
        prepare_statistics(config, schema, force=True)
    best_checkpoint = train(config)
    run_dir = resolve_run_dir(config)
    tag = resolve_dataset_tag(config)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "best_checkpoint": str(best_checkpoint),
                "training_plot": str(run_dir / f"training_{tag}.png"),
                "datadist_plot": str(run_dir / f"info_{tag}" / f"datadist_{tag}.png"),
                "summary": str(run_dir / f"summary_{tag}.txt"),
                "info_dir": str(run_dir / f"info_{tag}"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
