"""Explain the predictions of a trained model with small language models, and score the texts.

    python -m moeddi.explain --config moeddi --clean-dir data/standard \\
        --checkpoint results/runs/moeddi_DDI2025_e40_s2026/best_DDI2025.pt

Writes into `<checkpoint folder>/explain/` (or --out):
    evidence.jsonl              one record per test pair: what a text may say
    explanations_<writer>.jsonl the text of every writer with its checks
    summary.md / summary.json   pass rate of every check per writer

Literature (--literature, default `<data>/literature`): texts you put there are split into
passages; the best ones for each pair go into its record and the writers must cite them
(retrieval-augmented explanation, see moeddi/explain/literature.py). No folder, no citations.

Writers (--writers): `template` (no language model, the reference), `hf:<model id>`
(transformers; `pip install -r requirements-explain.txt`), `ollama:<name>` (a local Ollama).
A writer that cannot be loaded is reported and skipped. The checks measure faithfulness to
the model's own evidence, not pharmacology: see moeddi/explain/score.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from moeddi.core.config import load_config
from moeddi.core.storage import standard_dir
from moeddi.core.utils import select_device
from moeddi.data.clean_data import apply_clean_source
from moeddi.explain.evidence import build_records
from moeddi.explain.literature import Literature, attach_passages
from moeddi.explain.lm import DEFAULT_WRITERS, make_writer
from moeddi.explain.score import check, summarize, table


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf-8")
    temporary.replace(path)


def run(config: dict, checkpoint: Path, out: Path, writers: list[str], *, count: int,
        seed: int, device: str, literature: Path | None = None, passages: int = 3,
        log=print) -> dict[str, dict]:
    out.mkdir(parents=True, exist_ok=True)
    records = build_records(config, checkpoint, count=count, seed=seed, device=device)
    library = Literature.from_folder(literature) if literature else None
    covered = attach_passages(records, library, passages)
    write_jsonl(out / "evidence.jsonl", records)
    right = sum(record["correct"] for record in records)
    log(f"[explain] {len(records)} test pairs ({right} predicted right), evidence in {out}")
    if library is not None and len(library):
        log(f"[explain] literature: {len(library)} passages in {literature}; "
            f"{covered} of {len(records)} pairs got at least one")
    else:
        log(f"[explain] no literature ({literature}): explanations without citations")
    summaries: dict[str, dict] = {}
    for spec in writers:
        started = time.time()
        try:
            writer = make_writer(spec, device)
        except Exception as error:  # a missing package or model must not stop the others
            log(f"[explain] {spec}: not loaded ({type(error).__name__}: {error})")
            summaries[spec] = {"pairs": 0, "failed": f"{type(error).__name__}: {error}"}
            continue
        rows = []
        for record in records:
            text = writer.write(record)
            rows.append({
                "row": record["row"],
                "text": text,
                "checks": check(text, record),
                "support_group": record["support_group"],
                "correct": record["correct"],
                "passages": [passage["id"] for passage in record["passages"]],
            })
        write_jsonl(out / f"explanations_{writer.name}.jsonl", rows)
        summaries[writer.name] = summarize(rows)
        log(f"[explain] {writer.name}: faithful {summaries[writer.name]['faithful']:.1%} of "
            f"{len(rows)} texts, {time.time() - started:.0f} s")
        del writer
    (out / "summary.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    note = (
        "Pass rate of each check per writer (1 = every text passes). The checks compare a "
        "text with the evidence of the model it explains; they do not judge pharmacology."
    )
    (out / "summary.md").write_text(table(summaries) + "\n\n" + note + "\n", encoding="utf-8")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="moeddi")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--clean-dir", default=str(standard_dir()))
    parser.add_argument("--clean-variant")
    parser.add_argument("--out", type=Path, help="default: <checkpoint folder>/explain")
    parser.add_argument("--writers", nargs="+", default=list(DEFAULT_WRITERS))
    parser.add_argument("--count", type=int, default=200, help="test pairs to explain")
    parser.add_argument("--literature", type=Path,
                        help="folder of texts to cite (default: <data>/literature)")
    parser.add_argument("--passages", type=int, default=3, help="passages per pair")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    config = load_config(args.config)
    apply_clean_source(config, "DDI2025", args.clean_dir, args.clean_variant)
    out = args.out or args.checkpoint.parent / "explain"
    literature = args.literature or standard_dir().parent / "literature"
    summaries = run(config, args.checkpoint, out, args.writers, count=args.count,
                    seed=args.seed, device=str(select_device(args.device)),
                    literature=literature, passages=args.passages)
    print(table(summaries))


if __name__ == "__main__":
    main()
