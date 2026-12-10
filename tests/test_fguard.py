import json

import numpy as np
import pytest

from fguard.data import Example, label_sentences, to_example
from fguard.detect import Detector, response_score
from fguard.guard import ABSTAIN, Guard
from fguard.judge import GeminiJudge, parse_unsupported
from fguard.metrics import best_f1_threshold, conformal_recall_threshold, prf
from fguard.nli import NLIScorer, label_index
from fguard.text import BM25, sentences, terms, windows


class OverlapScorer:
    """Stand-in NLI: entailment = share of the hypothesis' content words found in the premise."""

    model_id = "overlap"

    def __init__(self, *a, **k):
        self.pairs = 0

    def score(self, premises, hyps):
        self.pairs += len(premises)
        out = []
        for p, h in zip(premises, hyps):
            hw, pw = set(terms(h)), set(terms(p))
            ent = len(hw & pw) / len(hw) if hw else 1.0
            out.append((ent, 1 - ent))
        return np.array(out).reshape(-1, 2)


CONTEXT = (
    "The Eiffel Tower is in Paris. It was completed in 1889 for the World's Fair. "
    "The tower is 330 metres tall. Gustave Eiffel's company designed and built it. "
    "Millions of people visit every year."
)


def make_example(response, spans=(), task="QA", question="Tell me about the Eiffel Tower"):
    sents = sentences(response)
    return Example("x", task, "m", question, CONTEXT, response, list(spans), sents, label_sentences(sents, list(spans)))


def test_sentences_keep_offsets():
    text = "Dr. Lee paid $3.50 on Jan. 5. It rained!\n- Item one\n- Item two."
    ss = sentences(text)
    assert [s.text for s in ss] == ["Dr. Lee paid $3.50 on Jan. 5.", "It rained!", "- Item one", "- Item two."]
    assert all(text[s.start : s.end] == s.text for s in ss)


def test_windows_and_bm25():
    ws = windows(CONTEXT, max_words=12)
    assert len(ws) >= 3 and all(len(w.split()) <= 12 or "." not in w[:-1] for w in ws)
    top = BM25(ws).top("How tall is the tower in metres?", 1)[0]
    assert "330 metres" in ws[top]
    table = " ".join(f"col{i}" for i in range(300))  # no sentence structure: word chunks
    assert all(len(w.split()) <= 80 for w in windows(table))


def test_ragtruth_row_parsing():
    row = {
        "id": "7",
        "task_type": "Summary",
        "model": "gpt-4",
        "query": "Summarize",
        "context": CONTEXT,
        "output": "The tower is in Paris. It is 500 metres tall.",
        "hallucination_labels": json.dumps([{"start": 29, "end": 44, "text": "500 metres tall", "label_type": "Evident Conflict"}]),
    }
    ex = to_example(row, "test")
    assert ex.label == 1 and ex.sent_labels == [0, 1] and ex.spans[0][2] == "Evident Conflict"
    assert to_example({**row, "hallucination_labels": "[]"}, "test").label == 0


def test_windowed_beats_lexical_on_paraphrase_and_flags_fabrication():
    ex = make_example("The tower stands in Paris. It was finished in 1925 by NASA.", spans=[(27, 59, "Evident Conflict")])
    det = Detector("windowed", OverlapScorer(), k=2)
    s = det.score([ex])[0]
    assert s[0].unsupported < s[1].unsupported and s[0].evidence and response_score(s) == s[1].unsupported
    full = Detector("full", OverlapScorer()).score([ex])[0]
    assert full[0].evidence == "(whole context)"
    lex = Detector("lexical").score([ex])[0]
    assert lex[1].unsupported > lex[0].unsupported
    with pytest.raises(ValueError):
        Detector("windowed")


def test_question_prefix_only_for_qa():
    sc = OverlapScorer()
    seen = []
    sc.score = lambda p, h: (seen.extend(p), np.ones((len(p), 2)) * 0.5)[1]
    Detector("windowed", sc, k=1).score([make_example("Paris.", task="QA"), make_example("Paris.", task="Summary")])
    assert seen[0].startswith("Question:") and not seen[1].startswith("Question:")


def test_metrics_and_conformal_guarantee():
    assert prf([1, 1, 0, 0], [1, 0, 1, 0]) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "flag_rate": 0.5}
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 0.8
    rng = np.random.default_rng(0)
    for alpha in (0.05, 0.1, 0.2):
        misses = []
        for _ in range(200):
            cal, new = rng.random(100), rng.random(200)
            t = conformal_recall_threshold(cal, alpha)
            misses.append((new < t).mean())
        assert np.mean(misses) <= alpha + 0.01
    assert conformal_recall_threshold([0.3, 0.6], 0.1) == float("-inf")  # too few points: flag everything


def test_guard_policies(tmp_path):
    rep = {"method": "lexical", "model": None, "k": 3, "sentence": {"threshold": 0.5}, "conformal": [{"alpha": 0.1, "threshold": 0.5}]}
    p = tmp_path / "lexical.json"
    p.write_text(json.dumps(rep))
    answer = "The Eiffel Tower is in Paris. Napoleon painted it purple in 1990."
    g = Guard.from_results(p, alpha=0.1)
    out = g.check(CONTEXT, answer)
    assert out["verdict"] == "unsupported" and [s["flagged"] for s in out["sentences"]] == [False, True]
    assert out["output"].endswith("1990. [unsupported]")
    assert Guard.from_results(p, policy="redact").check(CONTEXT, answer)["output"] == "The Eiffel Tower is in Paris."
    assert Guard.from_results(p, policy="abstain").check(CONTEXT, answer)["output"] == ABSTAIN
    assert Guard.from_results(p).check(CONTEXT, "The Eiffel Tower is in Paris.")["verdict"] == "supported"


def test_judge_parsing_and_cache(tmp_path):
    assert parse_unsupported('```json\n{"unsupported": [2]}\n```', 3) == [0, 1, 0]
    assert parse_unsupported("no json", 2) == [0, 0]
    from types import SimpleNamespace

    calls = {"n": 0}

    class Models:
        def generate_content(self, model, contents):
            calls["n"] += 1
            return SimpleNamespace(
                text='{"unsupported": [1]}',
                usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=5, thoughts_token_count=0),
            )

    j = GeminiJudge(cache=tmp_path / "j.sqlite", client=SimpleNamespace(models=Models()))
    ex = make_example("Napoleon built it. It is in Paris.")
    assert j.judge(ex)[0] == [1, 0] and j.judge(ex)[0] == [1, 0] and calls["n"] == 1


def test_nli_scorer_with_tiny_model(tmp_path):
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(set(terms(CONTEXT))), "paris", "tower"]
    (tmp_path / "vocab.txt").write_text("\n".join(dict.fromkeys(vocab)))
    tok = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
        id2label={0: "ENTAILMENT", 1: "neutral", 2: "Contradiction"},
        label2id={"ENTAILMENT": 0, "neutral": 1, "Contradiction": 2},
    )
    model = BertForSequenceClassification(cfg)
    sc = NLIScorer("tiny", device="cpu", cache=tmp_path / "nli.sqlite", model_obj=model, tokenizer=tok, batch_size=2)
    out = sc.score(["the tower is in paris"] * 3, ["paris", "tower", "paris"])
    assert out.shape == (3, 2) and np.all((out >= 0) & (out <= 1)) and sc.calls == 2  # duplicate pair scored once
    again = NLIScorer("tiny", device="cpu", cache=tmp_path / "nli.sqlite", model_obj=model, tokenizer=tok)
    assert np.allclose(again.score(["the tower is in paris"], ["tower"]), out[1]) and again.calls == 0  # from the disk cache
    assert label_index({0: "contradiction", 1: "entailment", 2: "neutral"}) == (1, 0)


def test_cli_eval_report_and_check(tmp_path, monkeypatch):
    import fguard.evaluate as ev
    import fguard.nli as nli
    from fguard.cli import main

    rng = np.random.default_rng(0)
    facts = ["The Eiffel Tower is in Paris.", "It was completed in 1889.", "The tower is 330 metres tall.", "Millions visit every year."]
    fakes = ["It was built by NASA in 1925.", "The tower is made of chocolate.", "Napoleon painted it purple."]

    def fake(n, split):
        out = []
        for i in range(n):
            spans, text = [], ""
            for _ in range(3):
                bad = rng.random() < 0.25
                s = rng.choice(fakes if bad else facts)
                if text:
                    text += " "
                if bad:
                    spans.append((len(text), len(text) + len(s), "Baseless"))
                text += s
            sents = sentences(text)
            out.append(
                Example(
                    f"{split}-{i}",
                    ["QA", "Summary"][i % 2],
                    "m",
                    "About the tower",
                    CONTEXT,
                    text,
                    spans,
                    sents,
                    label_sentences(sents, spans),
                )
            )
        return out

    monkeypatch.setattr(ev, "samples", lambda n_calib, n_test, seed: (fake(n_calib, "train"), fake(n_test, "test")))
    monkeypatch.setattr(nli, "NLIScorer", OverlapScorer)
    monkeypatch.chdir(tmp_path)
    main(["eval-all", "--n-calib", "60", "--n-test", "80"])
    for name in ("lexical", "full-small", "windowed-small", "full-base", "windowed-base"):
        assert (tmp_path / f"results/{name}.json").exists()
    rep = json.loads((tmp_path / "results/windowed-base.json").read_text())
    assert rep["response"]["auroc"] > 0.9 and len(rep["examples"]) == 80 and len(rep["conformal"]) == 4
    main(["report"])
    assert (tmp_path / "docs/detection.png").exists() and "windowed-base" in (tmp_path / "results/summary.md").read_text()
    (tmp_path / "ctx.txt").write_text(CONTEXT)
    main(["check", "--context", "ctx.txt", "--answer", "The tower is in Paris. It is made of chocolate."])
