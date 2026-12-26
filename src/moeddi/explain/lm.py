"""Writers: turn an evidence record into a short explanation.

`template` writes it without a language model (the reference: it says exactly the record).
`hf:<model id>` runs a small instruction-tuned model with transformers (the GPU machine;
`pip install -r requirements-explain.txt`). `ollama:<name>` asks a local Ollama server (a
laptop). Decoding is greedy, so a writer gives the same text for the same record.
"""

from __future__ import annotations

import json
import urllib.request

SYSTEM = (
    "You explain the output of a drug-drug interaction model to a pharmacist. "
    "Use only the facts you are given. Name both drugs, say what the model predicts, how "
    "confident it is, and which descriptor families of the molecules it relied on "
    "(call the families by the names you are given). "
    "Do not add mechanisms, doses, advice or numbers that are not in the facts. "
    "If literature passages are given, also say what they tell about this interaction, "
    "use nothing beyond them, and cite each passage you use by its tag, like [L1]. "
    "Write two to four plain sentences and nothing else."
)

# Small, open, not gated (Apache-2.0, Apache-2.0, MIT): 0.36, 1.5 and 3.8 billion weights.
DEFAULT_WRITERS = (
    "template",
    "hf:HuggingFaceTB/SmolLM2-360M-Instruct",
    "hf:Qwen/Qwen2.5-1.5B-Instruct",
    "hf:microsoft/Phi-3.5-mini-instruct",
)


def percent(value: float) -> str:
    return f"{round(100 * value)}%"


def facts(record: dict) -> str:
    """The facts of one record, one per line: all a writer is given."""
    predicted = record["predicted"]
    lines = [
        f"Drug A: {record['drug_a']}",
        f"Drug B: {record['drug_b']}",
        f"Model prediction: {predicted['text']}",
        f"Kind of interaction: {predicted['event_type']}, {predicted['group']}",
        f"Model confidence: {percent(predicted['probability'])}",
    ]
    for other in record["alternatives"]:
        lines.append(f"Next most likely ({percent(other['probability'])}): {other['text']}")
    if record["families"]:
        lines.append("Descriptor families the model relied on (share of its attention):")
        lines += [
            f"- {family['name']} ({percent(family['weight'])}): {family['note']}"
            for family in record["families"]
        ]
    else:
        lines.append("Descriptor families the model relied on: not available for this model")
    if record.get("passages"):
        lines.append("Literature passages (cite the ones you use by their tag):")
        lines += [
            f"[{passage['id']}] ({passage['source']}) {passage['text']}"
            for passage in record["passages"]
        ]
    return "\n".join(lines)


def messages(record: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": facts(record) + "\n\nWrite the explanation."},
    ]


def template_text(record: dict) -> str:
    predicted = record["predicted"]
    text = (
        f"For {record['drug_a']} and {record['drug_b']} the model predicts: "
        f"{predicted['text']} Its confidence is {percent(predicted['probability'])}."
    )
    if record["families"]:
        parts = [
            f"{family['name']} ({family['note']}, {percent(family['weight'])})"
            for family in record["families"]
        ]
        text += " The model relied on " + " and ".join(parts) + "."
    for passage in record.get("passages", [])[:1]:  # the best passage, word for word
        first = passage["text"].split(". ")[0].rstrip(".")
        text += f" The literature says: {first} [{passage['id']}]."
    return text


class TemplateWriter:
    name = "template"

    def write(self, record: dict) -> str:
        return template_text(record)


class HFWriter:
    """A causal language model from the Hugging Face hub, loaded once."""

    def __init__(self, model_id: str, device: str = "cpu", max_new_tokens: int = 160) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id.split("/")[-1]
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        self.model.eval()

    def _prompt(self, record: dict) -> str:
        chat = messages(record)
        try:
            return self.tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
        except Exception:  # a chat template without a system turn: put it in the user turn
            merged = [{"role": "user", "content": SYSTEM + "\n\n" + chat[1]["content"]}]
            return self.tokenizer.apply_chat_template(
                merged, tokenize=False, add_generation_prompt=True
            )

    def write(self, record: dict) -> str:
        inputs = self.tokenizer(self._prompt(record), return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class OllamaWriter:
    """A model served by a local Ollama (http://localhost:11434)."""

    def __init__(self, model: str, host: str = "http://localhost:11434",
                 max_new_tokens: int = 160) -> None:
        self.name = "ollama-" + model.replace(":", "-").replace("/", "-")
        self.model, self.host, self.max_new_tokens = model, host.rstrip("/"), max_new_tokens

    def write(self, record: dict) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": messages(record),
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": self.max_new_tokens},
        }).encode()
        request = urllib.request.Request(
            self.host + "/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())["message"]["content"].strip()


def make_writer(spec: str, device: str = "cpu"):
    """`template`, `hf:<model id>`, `ollama:<name>`; a bare model id means `hf:`."""
    if spec == "template":
        return TemplateWriter()
    kind, _, name = spec.partition(":")
    if kind == "ollama" and name:
        return OllamaWriter(name)
    if kind == "hf" and name:
        return HFWriter(name, device)
    if "/" in spec:
        return HFWriter(spec, device)
    raise ValueError(f"unknown writer {spec!r}: use template, hf:<model id> or ollama:<name>")
