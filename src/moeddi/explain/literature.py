"""Literature for the explanations (retrieval-augmented): passages the writers must cite.

Put the texts into one folder (default `data/literature/`, or `$MOEDDI_DATA_DIR/literature`):

    *.txt, *.md   plain text; one file = one source, split into passages of about 120 words
    *.jsonl       one JSON object per line: {"text": "...", "source": "...", "title": "..."}
                  (only "text" is needed; one line = one passage, long ones are split)

PDF files are not read: convert them to text first. For every explained pair the passages
that fit best are looked up with BM25 (drug names and the words of the predicted interaction
are the query) and attached to the evidence record as L1, L2, ... A writer is told to support
its text with them and to cite them as [L1]; `score.py` checks the citations. Retrieval is
by words only: a passage is found when it shares words with the query, not by meaning.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

WORDS_PER_PASSAGE = 120
STOP = set(
    "a an and are as at be been by can could for from has have in is it its may of on or "
    "that the their this to was were when which with without drug drugs".split()
)


def tokens(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if word not in STOP]


def split_passages(text: str, limit: int = WORDS_PER_PASSAGE) -> list[str]:
    """Paragraphs, merged or cut at sentence ends so that a passage has about `limit` words."""
    passages, current = [], []
    for paragraph in re.split(r"\n\s*\n", text):
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(paragraph.split())):
            if not sentence:
                continue
            if current and len(" ".join(current).split()) + len(sentence.split()) > limit:
                passages.append(" ".join(current))
                current = []
            current.append(sentence)
        if current and len(" ".join(current).split()) >= limit // 2:
            passages.append(" ".join(current))
            current = []
    if current:
        passages.append(" ".join(current))
    return passages


def load_passages(folder: str | Path) -> list[dict]:
    """Every passage of the folder: {"source", "text"}. A missing or empty folder gives []."""
    folder = Path(folder)
    found: list[dict] = []
    if not folder.is_dir():
        return found
    for path in sorted(folder.rglob("*")):
        if path.name.lower() == "readme.md" or not path.is_file():
            continue
        if path.suffix.lower() in (".txt", ".md"):
            for text in split_passages(path.read_text(encoding="utf-8", errors="replace")):
                found.append({"source": path.name, "text": text})
        elif path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                source = str(item.get("source") or item.get("title") or path.name)
                for text in split_passages(str(item.get("text", ""))):
                    found.append({"source": source, "text": text})
    return found


class Literature:
    """BM25 over the passages of a folder."""

    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self.counts = [Counter(tokens(passage["text"])) for passage in passages]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.mean_length = sum(self.lengths) / max(len(self.lengths), 1)
        seen = Counter(word for count in self.counts for word in count)
        total = len(passages)
        self.idf = {
            word: math.log(1 + (total - n + 0.5) / (n + 0.5)) for word, n in seen.items()
        }

    @classmethod
    def from_folder(cls, folder: str | Path) -> Literature:
        return cls(load_passages(folder))

    def __len__(self) -> int:
        return len(self.passages)

    def search(self, query: str, top: int = 3) -> list[dict]:
        """The `top` passages that share the most telling words with the query (none if no
        word is shared)."""
        words = set(tokens(query))
        scored = []
        for index, count in enumerate(self.counts):
            score = 0.0
            for word in words:
                frequency = count.get(word, 0)
                if frequency:
                    norm = 1 - self.b + self.b * self.lengths[index] / self.mean_length
                    score += self.idf[word] * frequency * (self.k1 + 1) / (
                        frequency + self.k1 * norm
                    )
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {**self.passages[index], "score": round(score, 3)} for score, index in scored[:top]
        ]


def query_of(record: dict) -> str:
    """What to look up for one record: the two drugs and the predicted interaction."""
    predicted = record["predicted"]
    return " ".join([record["drug_a"], record["drug_b"], predicted["text"], predicted["group"]])


def attach_passages(records: list[dict], literature: Literature | None, top: int = 3) -> int:
    """Give every record its passages (`passages`: id L1.., source, text). Returns how many
    records got at least one."""
    covered = 0
    for record in records:
        hits = literature.search(query_of(record), top) if literature and len(literature) else []
        record["passages"] = [
            {"id": f"L{number}", "source": hit["source"], "text": hit["text"]}
            for number, hit in enumerate(hits, start=1)
        ]
        covered += bool(hits)
    return covered
