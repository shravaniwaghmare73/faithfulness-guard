"""Sentence segmentation with character offsets, evidence windows, and lexical retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_ABBREV = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "st",
    "jr",
    "sr",
    "vs",
    "etc",
    "inc",
    "ltd",
    "co",
    "no",
    "fig",
    "e.g",
    "i.e",
    "u.s",
    "approx",
    "est",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOP = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
        "we",
        "you",
        "i",
        "not",
        "no",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "than",
        "then",
        "so",
        "such",
        "there",
        "here",
        "which",
        "who",
        "whom",
        "what",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "each",
        "also",
        "into",
        "about",
        "over",
        "after",
        "before",
    ]
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def sentences(text: str, min_chars: int = 3) -> list[Span]:
    """Split into sentences, keeping character offsets into `text`. Bullet lines and line breaks
    end a sentence; common abbreviations and decimals do not."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        before = text[start : m.start()].rstrip()
        last = before.split()[-1].rstrip(".").lower() if before.split() else ""
        if m.group(0).strip() == "" and "\n" not in m.group(0) and (last in _ABBREV or re.fullmatch(r"[a-z]", last)):
            continue
        _add(out, text, start, m.start(), min_chars)
        start = m.end()
    _add(out, text, start, len(text), min_chars)
    return out


def _add(out: list[Span], text: str, a: int, b: int, min_chars: int) -> None:
    seg = text[a:b]
    lead = len(seg) - len(seg.lstrip())
    seg = seg.strip()
    seg_clean = seg.lstrip("-*•·0123456789.) ").strip()
    if len(seg_clean) >= min_chars and re.search(r"[A-Za-z0-9]", seg_clean):
        out.append(Span(a + lead, a + lead + len(seg), seg))


def windows(text: str, max_words: int = 80, stride_sentences: int = 1) -> list[str]:
    """Overlapping evidence windows of whole sentences, each up to `max_words` words.
    Text without sentence structure (tables, JSON) falls back to overlapping word chunks."""
    sents = [s.text for s in sentences(text)]
    if not sents or max(len(s.split()) for s in sents) > 2 * max_words:
        words = text.split()
        step = max(1, max_words // 2)
        return [" ".join(words[i : i + max_words]) for i in range(0, max(1, len(words) - max_words // 2), step)] or [text]
    out = []
    for i in range(0, len(sents), stride_sentences):
        cur, n = [], 0
        for s in sents[i:]:
            w = len(s.split())
            if cur and n + w > max_words:
                break
            cur.append(s)
            n += w
        out.append(" ".join(cur))
        if i + len(cur) >= len(sents):
            break
    return out


def terms(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class BM25:
    """Okapi BM25 over the windows of one context: finds the evidence a sentence should be checked against."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.docs = [Counter(terms(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1) or 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = terms(query)
        out = []
        for d, dl in zip(self.docs, self.len):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[int]:
        s = self.scores(query)
        return sorted(range(len(s)), key=lambda i: -s[i])[:k]


def unsupported_term_ratio(claim: str, context: str) -> float:
    """Lexical baseline: share of the claim's content words (and numbers) that never occur in the context."""
    c = set(terms(claim))
    if not c:
        return 0.0
    ctx = set(terms(context))
    return len(c - ctx) / len(c)
