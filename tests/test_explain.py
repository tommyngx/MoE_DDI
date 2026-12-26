"""The explanation task: evidence records, writers and the faithfulness checks."""

import json

import numpy as np
import pandas as pd
import pytest

from moeddi.build.compute_features import BASE_NAMES
from moeddi.core.config import load_config
from moeddi.data.clean_data import apply_clean_source
from moeddi.explain import __main__ as explain_cli
from moeddi.explain import lm
from moeddi.explain.evidence import FAMILIES, build_records, choose_rows, fill, load_types
from moeddi.explain.literature import Literature, attach_passages, load_passages, split_passages
from moeddi.explain.score import check, families_named, summarize
from moeddi.training import engine

CODES = [6, 25, 29, 137, 209]  # five real interaction types of the T-DDI table


def _record(code, types, families=("PEOE_VSA", "SlogP_VSA"), others=(6, 25)):
    def described(c, probability):
        return {"code": c, "text": fill(types[c]["sentence"], "ALPHA", "BETAMOL"),
                "event_type": types[c]["event_type"], "group": types[c]["group"],
                "probability": probability}

    weights = (0.62, 0.38, 0.0)
    return {
        "row": 0, "drug_a": "ALPHA", "drug_b": "BETAMOL",
        "predicted": described(code, 0.87),
        "alternatives": [described(c, p) for c, p in zip(others, (0.09, 0.02), strict=True)],
        "true": {"code": code, "text": ""}, "correct": True, "support_group": "head",
        "families": [{"name": name, "weight": weight, "note": FAMILIES[name][0]}
                     for name, weight in zip(families, weights[: len(families)], strict=True)],
    }


def test_type_table_has_a_sentence_with_both_drugs_for_every_class():
    types = load_types()
    assert len(types) == 178 and min(types) == 1 and max(types) == 218
    assert all("drug_a" in t["sentence"] and "drug_b" in t["sentence"] for t in types.values())
    assert fill(types[29]["sentence"], "SILDENAFIL", "NITROGLYCERIN") == (
        "The risk or severity of hypotension can be increased when SILDENAFIL is combined "
        "with NITROGLYCERIN.")
    assert {t["event_type"] for t in types.values()} == {
        "Clinical event", "Pharmacodynamics", "Pharmacokinetics"}


def test_the_template_text_passes_every_check_for_every_interaction_type():
    types = load_types()
    for code in types:
        others = [c for c in (6, 25, 29) if c != code][:2]
        record = _record(code, types, others=others)
        result = check(lm.template_text(record), record)
        assert result["faithful"], (code, result, lm.template_text(record))
        bare = {**record, "families": []}  # a model without a router
        assert check(lm.template_text(bare), bare)["faithful"], code


def test_each_check_catches_its_own_kind_of_unfaithful_text():
    types = load_types()
    record = _record(29, types)  # hypotension, increased; alternatives: metabolism, bleeding
    good = lm.template_text(record)
    assert check(good, record)["faithful"]

    def failed(text):
        return sorted(name for name, passed in check(text, record).items() if not passed)

    assert failed(good.replace("BETAMOL", "the other drug")) == ["faithful", "names"]
    assert failed(good.replace("hypotension", "nausea")) == ["effect", "faithful"]
    assert failed(good.replace("PEOE_VSA", "MTPSA")) == ["faithful", "families"]
    assert failed(good.replace("87%", "99%")) == ["faithful", "numbers"]
    assert failed(good + " Patients should avoid the combination.") == ["clean", "faithful"]
    assert failed("ALPHA and BETAMOL.") == ["clean", "direction", "effect", "faithful",
                                            "families"]
    # the opposite direction is wrong here because no alternative lowers anything ...
    lowered = {**record, "alternatives": [record["alternatives"][1]]}  # bleeding: increased
    text = lm.template_text(lowered) + " So the effect is decreased."
    assert not check(text, lowered)["direction"]
    # ... and allowed when a listed alternative is a decrease
    assert check(good + " The metabolism of BETAMOL could instead be decreased.",
                 record)["direction"]


def test_families_are_recognised_by_code_name_in_any_spelling_or_by_description():
    assert families_named("It used PEOE VSA and slogp-vsa.") == {"PEOE_VSA", "SlogP_VSA"}
    assert families_named("based on the partial charge of the atoms") == {"PEOE_VSA"}
    assert families_named("EState_VSA") == {"EState_VSA"}
    assert families_named("VSA_EState") == {"VSA_EState"}
    assert families_named("polar surface area and lipophilicity") == {"MTPSA", "SlogP_VSA"}
    assert families_named("nothing of the kind") == set()


def test_rows_are_drawn_from_head_medium_and_tail():
    rows = np.arange(100)
    groups = np.array(["head"] * 90 + ["medium"] * 7 + ["tail"] * 3)
    chosen = choose_rows(rows, groups, 30, seed=1)
    assert len(chosen) == 30 and len(set(chosen.tolist())) == 30
    picked = groups[chosen]
    assert (picked == "tail").sum() == 3 and (picked == "medium").sum() == 7
    assert np.array_equal(chosen, choose_rows(rows, groups, 30, seed=1))
    assert len(choose_rows(rows, groups, 500, seed=1)) == 100  # never more than there are


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Toy clean tables named DDI2025 and a tiny MoEDDI trained on them for one epoch."""
    root = tmp_path_factory.mktemp("std")
    rng = np.random.default_rng(0)
    (root / "clean").mkdir()
    drugs = 30
    ids = [f"DB{i:03d}" for i in range(drugs)]
    table = pd.DataFrame(np.round(rng.normal(size=(drugs, len(BASE_NAMES))) * 20, 3),
                         columns=list(BASE_NAMES))
    table.insert(0, "id", ids)
    table.insert(0, "dataset", "DDI2025")
    table.to_parquet(root / "drug_descriptors.parquet")
    a = rng.integers(0, drugs, 700)
    b = (a + rng.integers(1, drugs, 700)) % drugs
    label = (a + b) % 5
    label[:300] = 0  # one big class and small ones
    split = np.array(["train"] * 450 + ["validation"] * 125 + ["test"] * 125, dtype=object)
    pd.DataFrame({
        "id_a": np.array(ids)[a], "id_b": np.array(ids)[b],
        "name_a": [f"DRUG{i}A" for i in a], "name_b": [f"DRUG{i}B" for i in b],
        "label": label, "label_raw": [str(CODES[i]) for i in label], "split": split,
    }).to_parquet(root / "clean" / "pairs_DDI2025.parquet")
    names = (list(BASE_NAMES[:12]) + [f"{n}ex" for n in BASE_NAMES[:12]]
             + [f"{n}+{n}" for n in BASE_NAMES[:12]]
             + [f"{x}*{y}" for x in BASE_NAMES[:6] for y in BASE_NAMES[6:12]])
    (root / "feature_names.txt").write_text("\n".join(names) + "\n")
    (root / "label_vocab_DDI2025.json").write_text(
        json.dumps({str(code): index for index, code in enumerate(CODES)}))
    config = load_config("moeddi")
    apply_clean_source(config, "DDI2025", root, None)
    config["model"].update(tddi_hidden_multipliers=[1], expert_hidden_dim=16, expert_dim=8,
                           router_hidden_dim=8, classifier_hidden_dim=16)
    config["data"]["batch_size"] = 32
    config["training"].update({"epochs": 1, "device": "cpu",
                               "run_dir": str(root / "run"), "early_stopping_patience": 5})
    return config, engine.train(config)


def test_records_hold_the_prediction_and_the_routing_of_the_model(trained):
    config, checkpoint = trained
    records = build_records(config, checkpoint, count=40, seed=3)
    assert len(records) == 40 and records == build_records(config, checkpoint, count=40, seed=3)
    types = load_types()
    for record in records:
        predicted = record["predicted"]
        assert predicted["code"] in CODES
        assert predicted["text"] == fill(types[predicted["code"]]["sentence"],
                                         record["drug_a"], record["drug_b"])
        assert record["correct"] == (predicted["code"] == record["true"]["code"])
        assert predicted["probability"] >= record["alternatives"][0]["probability"]
        assert record["support_group"] in ("head", "medium", "tail")
        # top-2 routing over the three families of the toy features
        families = record["families"]
        assert 1 <= len(families) <= 2 and {f["name"] for f in families} <= set(FAMILIES)
        assert sum(f["weight"] for f in families) == pytest.approx(1.0, abs=2e-3)
        assert families[0]["weight"] >= families[-1]["weight"]
        text = lm.facts(record)
        assert record["drug_a"] in text and predicted["text"] in text
        assert families[0]["name"] in text
        assert check(lm.template_text(record), record)["faithful"]
    assert {r["support_group"] for r in records} >= {"head"}


class _Parrot:
    """Stands in for a language model: repeats the template, and gets one pair wrong."""

    name = "parrot"

    def __init__(self):
        self.calls = 0

    def write(self, record):
        self.calls += 1
        text = lm.template_text(record)
        return text.replace(record["drug_b"], "another drug") if self.calls == 1 else text


def test_the_command_writes_evidence_texts_and_a_summary(trained, tmp_path, monkeypatch):
    config, checkpoint = trained
    real = lm.make_writer

    def make(spec, device="cpu"):
        return _Parrot() if spec == "parrot" else real(spec, device)

    monkeypatch.setattr(explain_cli, "make_writer", make)
    messages = []
    summaries = explain_cli.run(config, checkpoint, tmp_path / "out",
                                ["template", "parrot", "nonsense"], count=20, seed=0,
                                device="cpu", log=messages.append)
    assert summaries["template"]["faithful"] == 1.0 and summaries["template"]["pairs"] == 20
    assert summaries["parrot"]["faithful"] == 0.95 and summaries["parrot"]["names"] == 0.95
    assert "failed" in summaries["nonsense"] and any("not loaded" in m for m in messages)
    out = tmp_path / "out"
    assert len((out / "evidence.jsonl").read_text().splitlines()) == 20
    rows = [json.loads(line) for line in
            (out / "explanations_parrot.jsonl").read_text().splitlines()]
    assert len(rows) == 20 and not rows[0]["checks"]["faithful"] and rows[1]["checks"]["faithful"]
    assert "| parrot | 20 |" in (out / "summary.md").read_text()
    assert json.loads((out / "summary.json").read_text())["parrot"]["pairs"] == 20
    assert not list(out.glob(".*"))


def test_summary_splits_by_group_and_by_right_or_wrong_prediction():
    rows = [
        {"text": "a b c", "checks": {name: True for name in
                                      ("names", "effect", "direction", "families", "numbers",
                                       "clean", "grounded", "faithful")},
         "support_group": "tail", "correct": False},
        {"text": "a b", "checks": {**{name: True for name in
                                      ("names", "effect", "direction", "families", "numbers",
                                       "clean", "grounded")}, "faithful": False},
         "support_group": "head", "correct": True},
    ]
    summary = summarize(rows)
    assert summary["faithful"] == 0.5 and summary["faithful_tail"] == 1.0
    assert summary["faithful_head"] == 0.0 and summary["faithful_medium"] is None
    assert summary["faithful_when_model_wrong"] == 1.0 and summary["words"] == 2.5


def test_writers_are_chosen_by_name_and_ollama_is_asked_without_sampling(monkeypatch):
    assert lm.make_writer("template").name == "template"
    with pytest.raises(ValueError, match="unknown writer"):
        lm.make_writer("nonsense")
    sent = {}

    class _Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": "  a text  "}}).encode()

    def fake_open(request, timeout):
        sent.update(json.loads(request.data), url=request.full_url)
        return _Reply()

    monkeypatch.setattr(lm.urllib.request, "urlopen", fake_open)
    writer = lm.make_writer("ollama:llama3.2:latest")
    assert writer.name == "ollama-llama3.2-latest"
    assert writer.write(_record(29, load_types())) == "a text"
    assert sent["url"].endswith("/api/chat") and sent["model"] == "llama3.2:latest"
    assert sent["options"]["temperature"] == 0 and sent["stream"] is False
    assert sent["messages"][0]["role"] == "system"
    assert "hypotension" in sent["messages"][1]["content"]


# ---------------------------------------------------------------- literature (RAG)
HYPOTENSION = ("Concomitant use of ALPHA with nitrates such as BETAMOL causes marked hypotension. "
               "The fall in blood pressure can be severe, so clinicians should avoid the pair.")
BLEEDING = "Warfarin with aspirin raises the risk of bleeding. Monitor the INR closely."


def _library(tmp_path):
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "README.md").write_text("how to use this folder")
    (folder / "nitrates.txt").write_text(
        HYPOTENSION + "\n\n" + "Unrelated text about storage. " * 30)
    (folder / "notes.jsonl").write_text(
        json.dumps({"text": BLEEDING, "source": "Handbook 2020"}) + "\n\n"
        + json.dumps({"text": "Grapefruit juice inhibits CYP3A4.", "title": "Food effects"}) + "\n")
    return folder


def test_literature_folder_is_read_into_passages_with_their_source(tmp_path):
    passages = load_passages(_library(tmp_path))
    sources = [passage["source"] for passage in passages]
    assert "README.md" not in sources and "nitrates.txt" in sources
    assert "Handbook 2020" in sources and "Food effects" in sources
    assert load_passages(tmp_path / "nowhere") == []
    long_text = " ".join(f"Sentence number {i} has six words." for i in range(100))
    pieces = split_passages(long_text)
    assert len(pieces) >= 4 and all(len(piece.split()) <= 126 for piece in pieces)
    assert " ".join(pieces) == long_text  # nothing lost, nothing repeated


def test_search_finds_the_passage_about_the_pair_and_nothing_without_shared_words(tmp_path):
    library = Literature.from_folder(_library(tmp_path))
    best = library.search("ALPHA BETAMOL risk of hypotension increased", top=2)
    assert best[0]["source"] == "nitrates.txt" and "hypotension" in best[0]["text"]
    assert library.search("bleeding with warfarin")[0]["source"] == "Handbook 2020"
    assert library.search("zzzz qqqq") == [] and len(Literature([])) == 0


def test_passages_are_cited_and_the_citation_is_checked(tmp_path):
    types = load_types()
    record = _record(29, types)  # ALPHA + BETAMOL: hypotension increased
    library = Literature.from_folder(_library(tmp_path))
    assert attach_passages([record], library) == 1
    assert record["passages"][0]["id"] == "L1" and record["passages"][0]["source"] == "nitrates.txt"
    assert "[L1] (nitrates.txt)" in lm.facts(record)
    good = lm.template_text(record)
    assert "[L1]" in good and check(good, record)["faithful"]

    def failed(text):
        return sorted(name for name, passed in check(text, record).items() if not passed)

    assert failed(good.replace("[L1]", "[L9]")) == ["faithful", "grounded"]  # no such passage
    assert failed(good.replace(" [L1]", "")) == ["faithful", "grounded"]  # nothing cited
    bare = lm.template_text({**record, "passages": []})
    # a cited passage that shares no words with the text does not support it
    off_topic = {**record, "passages": [{"id": "L1", "source": "x",
                                         "text": "Grapefruit juice inhibits CYP3A4 enzymes."}]}
    assert not check(bare + " As shown in [L1].", off_topic)["grounded"]
    # advice is allowed when the cited passage gives it, and only then
    with_advice = good + " Clinicians should avoid the pair [L1]."
    assert check(with_advice, record)["clean"]
    assert not check(bare + " Patients should avoid it.", {**record, "passages": []})["clean"]
    # without literature a text must not cite, and the plain template stays faithful
    nothing = {**record, "passages": []}
    assert check(lm.template_text(nothing), nothing)["faithful"]
    assert not check(lm.template_text(nothing) + " [L1]", nothing)["grounded"]


def test_the_command_attaches_literature_and_reports_coverage(trained, tmp_path):
    config, checkpoint = trained
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "all.txt").write_text(
        "DRUG3A and DRUG7B: the metabolism can be decreased. CNS depression is reported "
        "with several pairs, and the risk of hypotension and of bleeding is increased.")
    messages = []
    summaries = explain_cli.run(config, checkpoint, tmp_path / "out", ["template"], count=15,
                                seed=0, device="cpu", literature=folder, log=messages.append)
    assert any("literature: 1 passages" in message for message in messages)
    records = [json.loads(line) for line in
               (tmp_path / "out" / "evidence.jsonl").read_text().splitlines()]
    assert all(record["passages"] and record["passages"][0]["id"] == "L1" for record in records)
    assert summaries["template"]["with_passages"] == 1.0
    assert summaries["template"]["grounded"] == 1.0 and summaries["template"]["faithful"] == 1.0
    none = explain_cli.run(config, checkpoint, tmp_path / "out2", ["template"], count=5, seed=0,
                           device="cpu", literature=tmp_path / "nowhere", log=messages.append)
    assert none["template"]["with_passages"] == 0.0 and none["template"]["faithful"] == 1.0
    assert any("no literature" in message for message in messages)
