"""Score every sentence of a response for how unsupported it is by the context.

Methods:
  windowed  BM25 picks the k context windows most related to the sentence; an NLI model checks
            the sentence against each; the sentence counts as supported if any window entails it.
  full      the whole context as one premise (truncated to the model's input length): the usual
            shortcut, and the reason long contexts get missed.
  lexical   share of the sentence's content words that never appear in the context (no model).

Sentence scores: unsupported = 1 - max P(entailment); contradiction = max P(contradiction).
A response's score is its highest sentence score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Example
from .text import BM25, unsupported_term_ratio, windows


@dataclass
class SentenceScore:
    index: int
    start: int
    end: int
    text: str
    unsupported: float
    contradiction: float
    evidence: str


class Detector:
    def __init__(self, method: str = "windowed", scorer=None, k: int = 3, max_words: int = 80, question_for_qa: bool = True):
        if method not in ("windowed", "full", "lexical"):
            raise ValueError(f"unknown method {method!r}")
        if method != "lexical" and scorer is None:
            raise ValueError(f"method {method!r} needs an NLI scorer")
        self.method, self.scorer, self.k, self.max_words, self.question_for_qa = method, scorer, k, max_words, question_for_qa

    def _prefix(self, ex: Example) -> str:
        return f"Question: {ex.question}\n" if self.question_for_qa and ex.task.lower() == "qa" and ex.question else ""

    def score(self, examples: list[Example]) -> list[list[SentenceScore]]:
        if self.method == "lexical":
            return [
                [
                    SentenceScore(i, s.start, s.end, s.text, unsupported_term_ratio(s.text, ex.question + " " + ex.context), 0.0, "")
                    for i, s in enumerate(ex.sents)
                ]  # fmt: skip
                for ex in examples
            ]
        premises, hyps, owner = [], [], []  # owner: (example, sentence, window text)
        for e, ex in enumerate(examples):
            prefix = self._prefix(ex)
            if self.method == "full":
                for i, s in enumerate(ex.sents):
                    premises.append(prefix + ex.context)
                    hyps.append(s.text)
                    owner.append((e, i, "(whole context)"))
                continue
            ws = windows(ex.context, self.max_words)
            bm = BM25(ws)
            for i, s in enumerate(ex.sents):
                for w in bm.top(s.text, self.k):
                    premises.append(prefix + ws[w])
                    hyps.append(s.text)
                    owner.append((e, i, ws[w]))
        probs = self.scorer.score(premises, hyps) if premises else np.zeros((0, 2))
        best: dict[tuple[int, int], list] = {}
        for (e, i, w), (ent, con) in zip(owner, probs):
            cur = best.setdefault((e, i), [0.0, 0.0, ""])
            if ent >= cur[0]:
                cur[0], cur[2] = ent, w
            cur[1] = max(cur[1], con)
        return [
            [
                SentenceScore(i, s.start, s.end, s.text, float(1 - best[(e, i)][0]), float(best[(e, i)][1]), best[(e, i)][2])
                for i, s in enumerate(ex.sents)
            ]
            for e, ex in enumerate(examples)
        ]


def response_score(sents: list[SentenceScore], field: str = "unsupported") -> float:
    return max((getattr(s, field) for s in sents), default=0.0)
