"""The guard as a library: check an answer against its sources before it reaches a user."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import nli
from .data import Example
from .detect import Detector
from .text import sentences

ABSTAIN = "I can't answer that reliably from the available sources."


@dataclass
class Guard:
    detector: Detector
    threshold: float
    policy: str = "annotate"  # annotate | redact | abstain

    @classmethod
    def from_results(cls, path: str | Path, alpha: float | None = 0.1, policy: str = "annotate", model: str | None = None) -> Guard:
        """Build from an evaluation result: the conformal threshold for `alpha` (recall >= 1 - alpha on
        hallucinated sentences), or the calibration-F1 threshold when alpha is None."""
        rep = json.loads(Path(path).read_text())
        if alpha is None:
            t = rep["sentence"]["threshold"]
        else:
            row = min(rep["conformal"], key=lambda r: abs(r["alpha"] - alpha))
            t = row["threshold"] if row["threshold"] is not None else float("-inf")
        scorer = None if rep["method"] == "lexical" else nli.NLIScorer(model or rep["model"])
        return cls(Detector(rep["method"], scorer, k=rep.get("k", 3)), t, policy)

    def check(self, context: str, answer: str, question: str = "", task: str = "QA") -> dict:
        ex = Example("adhoc", task, "", question, context, answer, [], sentences(answer), [])
        scored = self.detector.score([ex])[0]
        flags = [bool(s.unsupported >= self.threshold) for s in scored]
        report = {
            "verdict": "unsupported" if any(flags) else "supported",
            "threshold": self.threshold,
            "sentences": [
                {"text": s.text, "unsupported": round(s.unsupported, 4), "flagged": f, "evidence": s.evidence}
                for s, f in zip(scored, flags)
            ],
        }
        report["output"] = self.apply(answer, scored, flags)
        return report

    def apply(self, answer: str, scored, flags) -> str:
        if not any(flags):
            return answer
        if self.policy == "abstain":
            return ABSTAIN
        out, last = [], 0
        for s, f in zip(scored, flags):
            out.append(answer[last : s.end] + (" [unsupported]" if f and self.policy == "annotate" else ""))
            if f and self.policy == "redact":
                out[-1] = answer[last : s.start]
            last = s.end
        out.append(answer[last:])
        return " ".join("".join(out).split()) if self.policy == "redact" else "".join(out)
