"""Context assembly: dedupe, diversify, and label reranked passages for grounded, cited answers."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from config import settings


def passage_label(passage: Dict[str, Any]) -> str:
    """Human-readable provenance used in the prompt and the UI: title, date, page, origin."""
    title = passage.get("title") or passage.get("source") or "Document"
    parts = [str(title)]
    when = passage.get("doc_date") or passage.get("year")
    if when:
        parts.append(str(when))
    if passage.get("doc_type") == "pdf" and passage.get("page") not in (None, ""):
        parts.append(f"page {passage.get('page')}")
    if passage.get("origin") == "web":
        parts.append("live website")
    return " | ".join(parts)


class ContextBuilder:
    """
    Builds the final evidence block sent to the LLM.

    - Filters very short passages and near-duplicates
    - Limits passages per source document for diversity
    - Numbers passages [1]..[n] with provenance so the model can cite them
    """

    def __init__(
        self,
        max_source_per_file: int = settings.max_source_per_file,
        max_content_chunks: int = settings.max_content_chunks,
        min_text_length: int = settings.min_chunk_text_length,
    ):
        self.max_source_per_file = max_source_per_file
        self.max_content_chunks = max_content_chunks
        self.min_text_length = min_text_length

    def select(
        self,
        documents: List[Dict[str, Any]],
        max_chunks: Optional[int] = None,
        min_relevance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Pick diverse, non-duplicate passages in ranked order."""
        limit = min(max_chunks, self.max_content_chunks) if max_chunks else self.max_content_chunks
        selected: List[Dict[str, Any]] = []
        used_text = set()
        source_count: Dict[str, int] = defaultdict(int)

        for document in documents:
            text = (document.get("text") or "").strip()
            if len(text) < self.min_text_length:
                continue
            if min_relevance is not None and float(document.get("relevance", document.get("score", 0.0))) < min_relevance:
                continue
            text_key = " ".join(text[:300].lower().split())
            if text_key in used_text:
                continue
            source = document.get("source", "Unknown")
            if source_count[source] >= self.max_source_per_file:
                continue
            used_text.add(text_key)
            source_count[source] += 1
            selected.append(document)
            if len(selected) >= limit:
                break
        return selected

    @staticmethod
    def format_passages(passages: List[Dict[str, Any]], start: int = 1) -> str:
        """Numbered evidence block: `[n] <provenance>\\nURL: ...\\n<text>`."""
        blocks = []
        for i, p in enumerate(passages, start=start):
            lines = [f"[{i}] {passage_label(p)}"]
            if p.get("url"):
                lines.append(f"URL: {p['url']}")
            lines.append((p.get("text") or "").strip())
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    @staticmethod
    def to_source(passage: Dict[str, Any]) -> Dict[str, Any]:
        text = (passage.get("text") or "").strip()
        return {
            "source": passage.get("source", "Unknown"),
            "page": passage.get("page", ""),
            "score": round(float(passage.get("relevance", passage.get("score", 0.0))), 3),
            "url": passage.get("url", "") or "",
            "snippet": text[:240] + ("..." if len(text) > 240 else ""),
            "title": passage.get("title", "") or "",
            "doc_date": str(passage.get("doc_date") or passage.get("year") or ""),
            "origin": passage.get("origin", "document"),
        }

    def build(
        self,
        documents: List[Dict[str, Any]],
        max_chunks: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """Return `(numbered context, citation list, best relevance)`."""
        selected = self.select(documents, max_chunks=max_chunks)
        context = self.format_passages(selected)
        sources = [self.to_source(p) for p in selected]
        best = float(documents[0].get("relevance", documents[0].get("score", 0.0))) if documents else 0.0
        return context, sources, best
