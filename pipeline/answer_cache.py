"""
In-process cache of final answers for repeated standalone questions.

On a college website many students ask the same questions ("when do end-sem exams start?"), and
each LLM answer costs ~5 000 tokens of a small free-tier daily budget. Serving repeats from memory
saves that budget and answers instantly.

Safety rules (enforced by the caller and by `key`):
* Only standalone questions are cached: a follow-up depends on the conversation, so requests with
  history are never looked up or stored.
* The key includes the knowledge-base version, so a refreshed index never serves stale answers.
* The key is built from the guardrail-redacted question, so no personal data is stored.
* Entries expire after `ttl_seconds`; the cache holds at most `max_entries` (least recently used
  are dropped first).
"""

import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple

_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_question(text: str) -> str:
    """Case, punctuation and whitespace-insensitive form of a question."""
    return " ".join(_NON_WORD.sub(" ", (text or "").lower()).split())


class AnswerCache:
    def __init__(self, ttl_seconds: int, max_entries: int = 1000):
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._data: "OrderedDict[Tuple[str, str], Tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.ttl_seconds > 0

    @staticmethod
    def key(question: str, index_version: str) -> Tuple[str, str]:
        return (normalize_question(question), index_version or "")

    def get(self, question: str, index_version: str) -> Optional[Any]:
        if not self.enabled:
            return None
        k = self.key(question, index_version)
        now = time.monotonic()
        with self._lock:
            item = self._data.get(k)
            if item is None or item[0] < now:
                if item is not None:
                    del self._data[k]
                self.misses += 1
                return None
            self._data.move_to_end(k)
            self.hits += 1
            return item[1]

    def put(self, question: str, index_version: str, value: Any) -> None:
        if not self.enabled or not normalize_question(question):
            return
        k = self.key(question, index_version)
        with self._lock:
            self._data[k] = (time.monotonic() + self.ttl_seconds, value)
            self._data.move_to_end(k)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
