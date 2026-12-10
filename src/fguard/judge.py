"""LLM-as-judge baseline: Gemini marks which numbered sentences the context does not support.

For comparison only (it costs a request per response). Replies are cached on disk, requests
are paced under the free-tier limit, transient errors are retried, and a used-up daily quota
stops the run cleanly so it can be resumed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections import deque
from pathlib import Path

from .data import Example

PROMPT = """You check answers written from source material. Decide, for each numbered sentence of the ANSWER, \
whether the SOURCE supports it. A sentence is unsupported if it states anything that conflicts with the source \
or that the source does not say (general knowledge does not count as support).

QUESTION OR TASK:
{question}

SOURCE:
{context}

ANSWER (numbered sentences):
{numbered}

Reply with JSON only: {{"unsupported": [<numbers of unsupported sentences>]}}"""


class DailyQuotaExhausted(RuntimeError):
    pass


class GeminiJudge:
    def __init__(self, model: str = "gemini-3.5-flash-lite", rpm: int = 12, cache: Path = Path("cache/judge.sqlite"), client=None):
        self.model, self.rpm, self.client = model, rpm, client
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache))
        self.db.execute("CREATE TABLE IF NOT EXISTS reply (k TEXT PRIMARY KEY, text TEXT, seconds REAL, tokens INTEGER)")
        self.sent: deque[float] = deque()

    def _client(self):
        if self.client is None:
            from google import genai

            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise SystemExit("GEMINI_API_KEY is not set: copy .env.example to .env and add it")
            self.client = genai.Client(api_key=key)
        return self.client

    def _pace(self) -> None:
        now = time.monotonic()
        while self.sent and now - self.sent[0] > 60:
            self.sent.popleft()
        if len(self.sent) >= self.rpm:
            time.sleep(60 - (now - self.sent[0]) + 0.2)
        self.sent.append(time.monotonic())

    def ask(self, prompt: str) -> tuple[str, float, int]:
        k = hashlib.sha1(f"{self.model}\x00{prompt}".encode()).hexdigest()
        row = self.db.execute("SELECT text, seconds, tokens FROM reply WHERE k=?", (k,)).fetchone()
        if row:
            return row
        for attempt in range(5):
            self._pace()
            t0 = time.monotonic()
            try:
                r = self._client().models.generate_content(model=self.model, contents=prompt)
            except Exception as e:
                msg = str(e)
                if "429" in msg and re.search(r"per ?day|PerDay", msg, re.I):
                    raise DailyQuotaExhausted(msg) from e
                if attempt == 4 or not re.search(r"429|500|502|503|504|timeout|unavailable", msg, re.I):
                    raise
                m = re.search(r"retry\D{0,12}(\d+(?:\.\d+)?)\s*s", msg, re.I)
                time.sleep(float(m.group(1)) if m else 2**attempt * 2)
                continue
            u = r.usage_metadata
            tokens = ((u and u.prompt_token_count) or 0) + ((u and u.candidates_token_count) or 0) + ((u and u.thoughts_token_count) or 0)
            out = (r.text or "", time.monotonic() - t0, tokens)
            self.db.execute("INSERT OR REPLACE INTO reply VALUES (?,?,?,?)", (k, *out))
            self.db.commit()
            return out
        raise RuntimeError("unreachable")

    def judge(self, ex: Example) -> tuple[list[int], float, int]:
        numbered = "\n".join(f"{i + 1}. {s.text}" for i, s in enumerate(ex.sents))
        text, secs, tokens = self.ask(PROMPT.format(question=ex.question or "(none)", context=ex.context, numbered=numbered))
        return parse_unsupported(text, len(ex.sents)), secs, tokens


def parse_unsupported(text: str, n: int) -> list[int]:
    """0/1 per sentence from the judge's JSON (tolerates code fences and stray text)."""
    m = re.search(r"\{.*\}", text, re.S)
    nums = []
    if m:
        try:
            nums = json.loads(m.group(0)).get("unsupported", [])
        except (json.JSONDecodeError, AttributeError):
            nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
    flagged = {int(x) for x in nums if str(x).lstrip("-").isdigit()}
    return [int(i + 1 in flagged) for i in range(n)]
