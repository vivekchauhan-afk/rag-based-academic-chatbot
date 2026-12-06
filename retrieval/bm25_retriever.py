"""BM25 keyword retriever with punctuation-safe alphanumeric tokenization."""

import re
from typing import Any, Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms, ignoring punctuation."""
    return _TOKEN_RE.findall((text or "").lower())


def _chunk_search_text(chunk: Dict[str, Any]) -> str:
    # Header carries title/date/section (e.g. "42nd BoG Minutes | 2017 | BoG 42.5"), which is
    # exactly what keyword queries like "42nd BoG minutes" need to match.
    return " ".join(
        str(chunk.get(k) or "") for k in ("header", "title", "source", "text")
    )


class BM25Retriever:
    """Handles lexical keyword-based retrieval using BM25Okapi."""

    def __init__(self, metadata: List[Dict[str, Any]]):
        self.metadata = metadata
        self.tokenized_corpus = [tokenize_text(_chunk_search_text(chunk)) for chunk in metadata]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def search_with_scores(self, query: str, top_k: int = 30) -> List[Tuple[int, float]]:
        if self.bm25 is None or not self.metadata:
            return []
        tokenized_query = tokenize_text(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        k = min(top_k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        ranked = top[np.argsort(-scores[top])]
        positive = [(int(i), float(scores[i])) for i in ranked if scores[i] > 0]
        if positive:
            return positive

        # Fallback for tiny corpora (e.g., N <= 3) where Okapi IDF collapses to 0.
        query_set = set(tokenized_query)
        overlaps = [
            (len(query_set.intersection(tokens)), idx)
            for idx, tokens in enumerate(self.tokenized_corpus)
        ]
        overlaps = sorted(((cnt, idx) for cnt, idx in overlaps if cnt > 0), reverse=True)
        return [(idx, float(cnt)) for cnt, idx in overlaps[:top_k]]

    def search(self, query: str, top_k: int = 30) -> List[int]:
        """Return the top-k matching document indices ranked by BM25 score."""
        return [idx for idx, _ in self.search_with_scores(query, top_k)]
