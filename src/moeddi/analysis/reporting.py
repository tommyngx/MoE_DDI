from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from moeddi.core.schema import DatasetSchema
from moeddi.data.preprocessing import TrainStatistics


def _section(lines: list[str], title: str) -> None:
    lines.extend(["", f"[{title}]", "-" * (len(title) + 2)])


def _format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.8f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def write_run_summary(
    run_dir: str | Path,
    config: dict,
    schema: DatasetSchema,
    statistics: TrainStatistics,
    parameter_summary: dict[str, int],
    device: str,
    history: list[dict],
    *,
    test_metrics: dict | None = None,
) -> Path:
    """Write a paper-ready plain-text summary of setup, training, and results."""
    run_dir = Path(run_dir)
    lines = [
        "MoEDDI EXPERIMENT SUMMARY",
        "=" * 80,
        f"Generated UTC: {datetime.now(UTC).isoformat()}",
    ]

    _section(lines, "Run")
    lines.extend(
        [
            f"Run name: {config['run_name']}",
            f"Run directory: {run_dir}",
            f"Seed: {config['seed']}",
            f"Device: {device}",
        ]
    )

    data_config = config["data"]
    _section(lines, "Data")
    lines.extend(
        [
            f"Input directory: {data_config['root']}",
            f"Train files: {_format_value(data_config['train_files'])}",
            f"Validation files: {_format_value(data_config['validation_files'])}",
            f"Test files: {_format_value(data_config['test_files'])}",
            f"Feature count: {schema.num_features}",
            f"Class count: {data_config['num_classes']}",
            f"Rows used for train statistics: {statistics.count}",
            f"Schema fingerprint: {schema.fingerprint}",
            f"Original class-ID range: {statistics.label_values.min()}–"
            f"{statistics.label_values.max()}",
        ]
    )

    _section(lines, "Model")
    lines.extend(
        [
            f"Model: {config['model']['name']}",
            f"Total parameters: {parameter_summary['total']:,}",
            f"Trainable parameters: {parameter_summary['trainable']:,}",
        ]
    )
    for key, value in config["model"].items():
        if key != "name":
            lines.append(f"{key}: {_format_value(value)}")

    _section(lines, "Optimization")
    lines.append("Optimizer: AdamW")
    for key, value in config["training"].items():
        lines.append(f"{key}: {_format_value(value)}")
    for key, value in config["loss"].items():
        lines.append(f"loss.{key}: {_format_value(value)}")
    lines.append(f"batch_size: {data_config['batch_size']}")

    if history:
        selection_metric = config["training"]["selection_metric"]
        selected = max(
            history, key=lambda row: float(row["validation"][selection_metric])
        )
        last = history[-1]
        completed_epochs = sum(int(row["epoch"] > 0) for row in history)
        _section(lines, "Training and validation result")
        lines.extend(
            [
                f"Completed epochs: {completed_epochs}",
                f"Selection metric: {selection_metric}",
                f"Selected epoch: {selected['epoch']}",
                f"Selected validation accuracy: "
                f"{selected['validation']['accuracy']:.8f}",
                f"Selected validation macro_f1: "
                f"{selected['validation']['macro_f1']:.8f}",
                f"Selected validation loss: "
                f"{selected['validation'].get('loss', float('nan')):.8f}",
                f"Last train loss: {last['train_classification_loss']:.8f}",
                f"Last validation loss: "
                f"{last['validation'].get('loss', float('nan')):.8f}",
                f"Elapsed seconds: {last['elapsed_seconds']:.2f}",
            ]
        )

    if test_metrics:
        _section(lines, "Held-out test result")
        preferred_order = [
            "num_samples",
            "ensemble_size",
            "loss",
            "accuracy",
            "micro_f1",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
            "top_1_accuracy",
            "top_3_accuracy",
            "top_5_accuracy",
            "ece",
            "mean_entropy",
            "mean_variance",
            "mean_mutual_information",
            "mean_confidence",
            "throughput_samples_per_sec",
        ]
        for key in preferred_order:
            if key in test_metrics:
                lines.append(f"{key}: {_format_value(test_metrics[key])}")

    from moeddi.core.config import resolve_dataset_tag

    tag = resolve_dataset_tag(config)

    _section(lines, "Artifacts")
    lines.extend(
        [
            f"Best checkpoint: {run_dir / f'best_{tag}.pt'}",
            f"Configuration: {run_dir / f'info_{tag}' / 'resolved_config.yaml'}",
            f"Training history: {run_dir / f'info_{tag}' / 'history.yaml'}",
            f"Test metrics: {run_dir / f'info_{tag}' / 'test_metrics.yaml'}",
            f"Training plot: {run_dir / f'training_{tag}.png'}",
            f"Class distribution plot: {run_dir / f'info_{tag}' / f'datadist_{tag}.png'}",
            f"t-SNE plot: {run_dir / f'info_{tag}' / 'tsne_top10_classes.png'}",
        ]
    )
    lines.extend(
        [
            "",
            "Note: bounded smoke/debug runs must not be reported as full-dataset results.",
            "",
        ]
    )

    tagged_path = run_dir / f"summary_{tag}.txt"
    run_dir.mkdir(parents=True, exist_ok=True)
    tagged_path.write_text("\n".join(lines), encoding="utf-8")
    return tagged_path
