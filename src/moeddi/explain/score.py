"""Does an explanation say what its record says, and nothing else?

Every check compares the text with the evidence record it was written from, so it measures
faithfulness to the MODEL (what was predicted, how sure, on which descriptor families), not
whether the pharmacology is right. A text passes (`faithful`) when all checks pass:

  names      both drug names are in the text
  effect     at least 60 % of the content words of the predicted interaction are in it
  direction  it has the direction of the prediction (increase / decrease) and no opposite
             one, unless a listed alternative has it
  families   the family with the largest weight is named, and no family is named that the
             record does not list
  numbers    every percentage in the text is one of the record's (within one point)
  clean      15 to 130 words (180 with literature), and no dose or advice words that are
             not in a given passage
  grounded   with literature passages: at least one is cited as [L1], every cited tag
             exists, and the text shares at least three content words with each passage it
             cites. Without passages: no citation at all

A percentage, a direction word or an advice word that stands in a given passage is allowed.
`grounded` is about citing what was given; it does not tell whether the passage is true or
the best one (retrieval is by shared words), and three shared words are a weak test: a text
that names the drugs and the effect shares them with any passage about that pair. Whether a
cited passage really supports a sentence needs a reader.
"""

from __future__ import annotations

import re

from moeddi.explain.evidence import FAMILIES
from moeddi.explain.literature import tokens

STOP = set(
    "a an and are as be by can cause could drug_a drug_b for has in is it its may of on or "
    "potentially result resulting risk severity than that the to when which with combined "
    "combination higher level".split()
)
UP = ("increas", "higher", "rais", "elevat", "enhanc", "worsen")
DOWN = ("decreas", "reduc", "lower", "diminish")
ADVICE = (" mg", "dose", "dosage", "should", "recommend", "avoid", "consult", "monitor",
          "contraindicat")


def _stem(word: str) -> str:
    return word[: max(5, len(word) - 3)]


def content_words(sentence: str, drug_a: str, drug_b: str) -> list[str]:
    """Words of a filled interaction sentence that carry its meaning (no names, no direction)."""
    plain = sentence.lower().replace(drug_a.lower(), " ").replace(drug_b.lower(), " ")
    words = [word.strip(".,;:()") for word in plain.split()]
    return [
        word for word in words
        if word and word not in STOP and not word.startswith(UP + DOWN)
    ]


def _directions(text: str) -> tuple[bool, bool]:
    lowered = text.lower()
    return any(stem in lowered for stem in UP), any(stem in lowered for stem in DOWN)


def families_named(text: str) -> set[str]:
    """Descriptor families a text names, by code name (any spelling) or by description."""
    lowered = text.lower()
    squeezed = re.sub(r"[\s_\-]", "", lowered)
    named = set()
    for name, (_, aliases) in FAMILIES.items():
        code = name.lower().replace("_", "")
        if code in squeezed or any(alias in lowered for alias in aliases):
            named.add(name)
    return named


def check(text: str, record: dict) -> dict[str, bool]:
    lowered = text.lower()
    predicted = record["predicted"]
    passages = record.get("passages", [])
    given = " ".join(passage["text"] for passage in passages).lower()
    words = content_words(predicted["text"], record["drug_a"], record["drug_b"])
    found = sum(_stem(word) in lowered for word in words)
    up, down = _directions(predicted["text"])
    said_up, said_down = _directions(text)
    others_up = any(_directions(other["text"])[0] for other in record["alternatives"])
    others_down = any(_directions(other["text"])[1] for other in record["alternatives"])
    given_up, given_down = _directions(given)  # a direction that a passage states is allowed
    others_up, others_down = others_up or given_up, others_down or given_down
    direction = (not up or said_up) and (not down or said_down)
    direction = direction and (up or others_up or not said_up)
    direction = direction and (down or others_down or not said_down)

    listed = [family["name"] for family in record["families"]]
    named = families_named(text)
    families = named <= set(listed) and (not listed or listed[0] in named)

    allowed = [100 * predicted["probability"]]
    allowed += [100 * other["probability"] for other in record["alternatives"]]
    allowed += [100 * family["weight"] for family in record["families"]]
    allowed += [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*%", given)]
    stated = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    numbers = all(any(abs(value - known) <= 1.0 for known in allowed) for value in stated)

    cited = set(re.findall(r"\[(L\d+)\]", text))
    known = {passage["id"]: passage["text"] for passage in passages}
    said = set(tokens(re.sub(r"\[L\d+\]", " ", text)))
    grounded = cited <= set(known) and bool(cited) == bool(passages)
    grounded = grounded and all(len(said & set(tokens(known[tag]))) >= 3 for tag in cited)

    count = len(text.split())
    advice = [word for word in ADVICE if word in lowered and word not in given]
    result = {
        "names": record["drug_a"].lower() in lowered and record["drug_b"].lower() in lowered,
        "effect": bool(words) and found / len(words) >= 0.6,
        "direction": direction,
        "families": families,
        "numbers": numbers,
        "clean": 15 <= count <= (180 if passages else 130) and not advice,
        "grounded": grounded,
    }
    result["faithful"] = all(result.values())
    return result


CHECKS = ("names", "effect", "direction", "families", "numbers", "clean", "grounded", "faithful")


def summarize(rows: list[dict]) -> dict:
    """Pass rates of one writer. `rows` hold `text`, `checks` and the record's
    `support_group` and `correct`."""
    def rate(subset: list[dict], key: str = "faithful") -> float | None:
        return round(sum(row["checks"][key] for row in subset) / len(subset), 4) if subset else None

    summary = {"pairs": len(rows)}
    summary.update({name: rate(rows, name) for name in CHECKS})
    summary["words"] = round(sum(len(row["text"].split()) for row in rows) / max(len(rows), 1), 1)
    summary["with_passages"] = round(
        sum(bool(row.get("passages")) for row in rows) / max(len(rows), 1), 4
    )
    for group in ("head", "medium", "tail"):
        summary[f"faithful_{group}"] = rate([r for r in rows if r["support_group"] == group])
    summary["faithful_when_model_right"] = rate([r for r in rows if r["correct"]])
    summary["faithful_when_model_wrong"] = rate([r for r in rows if not r["correct"]])
    return summary


def table(summaries: dict[str, dict]) -> str:
    columns = ("pairs", *CHECKS, "words", "with_passages", "faithful_tail",
               "faithful_when_model_wrong")
    lines = ["| Writer | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for writer, summary in summaries.items():
        cells = ["n/a" if summary.get(c) is None else str(summary[c]) for c in columns]
        lines.append(f"| {writer} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
