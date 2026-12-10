"""RAGTruth: RAG responses from six LLMs with human-annotated hallucination spans.

Source: `wandb/RAGTruth-processed` on Hugging Face (MIT), a processed copy of RAGTruth
(Niu et al., ACL 2024). Three task types: question answering, news summarisation and
data-to-text (writing about structured business data). Each response comes with
character spans that annotators marked as unsupported by or conflicting with the context.

A response sentence is labelled hallucinated when it overlaps an annotated span; a response
is hallucinated when it has at least one span.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from .text import Span, sentences

DATASET = "wandb/RAGTruth-processed"


@dataclass
class Example:
    id: str
    task: str
    model: str
    question: str
    context: str
    response: str
    spans: list[tuple[int, int, str]]  # (start, end, label type) in `response`
    sents: list[Span] = field(default_factory=list)
    sent_labels: list[int] = field(default_factory=list)

    @property
    def label(self) -> int:
        return int(bool(self.spans))


def parse_spans(raw) -> list[tuple[int, int, str]]:
    items = json.loads(raw) if isinstance(raw, str) else (raw or [])
    return [(int(s["start"]), int(s["end"]), s.get("label_type", "")) for s in items if "start" in s and "end" in s]


def label_sentences(sents: list[Span], spans: list[tuple[int, int, str]]) -> list[int]:
    return [int(any(a < s.end and s.start < b for a, b, _ in spans)) for s in sents]


def question_of(row: dict) -> str:
    q = row.get("query") or ""
    return q.strip()


def to_example(row: dict, split: str) -> Example:
    resp = row["output"]
    spans = parse_spans(row.get("hallucination_labels"))
    sents = sentences(resp)
    return Example(
        id=f"{split}-{row['id']}", task=row["task_type"], model=row.get("model", ""), question=question_of(row),
        context=row["context"], response=resp, spans=spans, sents=sents, sent_labels=label_sentences(sents, spans),
    )  # fmt: skip


def load(split: str, n: int | None = None, seed: int = 13, only_good: bool = True) -> list[Example]:
    """A sample stratified by task type and label, so small runs keep the dataset's mix."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    rows = [r for r in ds if not only_good or r.get("quality", "good") == "good"]
    exs = [to_example(r, split) for r in rows]
    exs = [e for e in exs if e.sents]
    if n is None or n >= len(exs):
        return exs
    rng = random.Random(seed)
    groups: dict[tuple[str, int], list[Example]] = {}
    for e in exs:
        groups.setdefault((e.task, e.label), []).append(e)
    out = []
    for key in sorted(groups):
        g = groups[key]
        k = round(n * len(g) / len(exs))
        out += rng.sample(g, min(k, len(g)))
    rng.shuffle(out)
    return out
