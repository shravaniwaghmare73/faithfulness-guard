"""NLI cross-encoders as (premise, hypothesis) -> P(entailment), P(contradiction), with a disk cache."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np

MODELS = {
    "small": "cross-encoder/nli-deberta-v3-small",
    "base": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def label_index(id2label: dict) -> tuple[int, int]:
    names = {int(i): str(n).lower() for i, n in id2label.items()}
    ent = next((i for i, n in names.items() if n.startswith("entail")), None)
    con = next((i for i, n in names.items() if n.startswith("contra")), None)
    if ent is None or con is None:
        raise ValueError(f"cannot find entailment/contradiction labels in {id2label}")
    return ent, con


class PairCache:
    def __init__(self, path: Path | None):
        self.db, self.lock = None, threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS nli (k TEXT PRIMARY KEY, ent REAL, con REAL)")

    @staticmethod
    def key(model: str, premise: str, hypothesis: str) -> str:
        return hashlib.sha1(f"{model}\x00{premise}\x00{hypothesis}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, tuple[float, float]]:
        if not self.db or not keys:
            return {}
        out = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                q = f"SELECT k, ent, con FROM nli WHERE k IN ({','.join('?' * len(chunk))})"
                out.update({k: (e, c) for k, e, c in self.db.execute(q, chunk)})
        return out

    def put_many(self, rows: list[tuple[str, float, float]]) -> None:
        if self.db and rows:
            with self.lock:
                self.db.executemany("INSERT OR REPLACE INTO nli VALUES (?,?,?)", rows)
                self.db.commit()


class NLIScorer:
    def __init__(self, model: str = "base", device: str | None = None, batch_size: int = 16, max_length: int = 384,
                 cache: Path | None = Path("cache/nli.sqlite"), model_obj=None, tokenizer=None, progress: bool = True):  # fmt: skip
        self.model_id = MODELS.get(model, model)
        self.batch_size, self.max_length = batch_size, max_length
        self.cache = PairCache(cache)
        self._model, self._tok = model_obj, tokenizer
        self.device = device
        self.calls = 0
        self.progress = progress

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self.device = self.device or pick_device()
        self._model.to(self.device).eval()
        self.ent, self.con = label_index(self._model.config.id2label)

    def score(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """Array of shape (n, 2): P(entailment), P(contradiction) for each pair."""
        keys = [PairCache.key(self.model_id, p, h) for p, h in zip(premises, hypotheses)]
        known = self.cache.get_many(list(set(keys)))
        todo = sorted({k: i for i, k in enumerate(keys) if k not in known}.values(), key=lambda i: len(premises[i]) + len(hypotheses[i]))
        if todo:
            import torch

            if self._model is None or not hasattr(self, "ent"):
                self._load()
            with torch.inference_mode():
                for b in range(0, len(todo), self.batch_size):
                    idx = todo[b : b + self.batch_size]
                    enc = self._tok([premises[i] for i in idx], [hypotheses[i] for i in idx], truncation="longest_first",
                                    max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)  # fmt: skip
                    probs = torch.softmax(self._model(**enc).logits.float(), dim=-1).cpu().numpy()
                    rows = [(keys[i], float(p[self.ent]), float(p[self.con])) for i, p in zip(idx, probs)]
                    self.cache.put_many(rows)  # saved batch by batch, so an interrupted run resumes where it stopped
                    known.update({k: (e, c) for k, e, c in rows})
                    self.calls += len(idx)
                    if self.progress and (b // self.batch_size) % 100 == 99:
                        print(f"    NLI {b + len(idx)}/{len(todo)} new pairs", flush=True)
        return np.array([known[k] for k in keys], dtype=float).reshape(-1, 2)
