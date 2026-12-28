"""Cross-encoder reranker (bge-reranker-v2-m3 by default) producing 0..1 relevance scores."""

from typing import Any, Callable, Dict, List, Optional

import torch
from sentence_transformers import CrossEncoder

from config import load_hf_model, resolve_device, settings


def _indexed_text(doc: Dict[str, Any]) -> str:
    header = doc.get("header") or ""
    text = doc.get("text") or ""
    return f"{header}\n{text}" if header else text


# Positive metadata priors (authority, year, recency) only reorder passages the cross-encoder already
# finds relevant. Below this relevance they shrink proportionally, so a boost cannot lift an
# unrelated Handbook or fee page above the one passage that actually matches. Penalties stay whole.
PRIOR_RELEVANCE_FLOOR = 0.2


def scaled_prior(prior: float, relevance: float) -> float:
    if prior <= 0 or relevance >= PRIOR_RELEVANCE_FLOOR:
        return prior
    return prior * max(relevance, 0.0) / PRIOR_RELEVANCE_FLOOR


class DocumentReranker:
    """
    Scores (query, passage) pairs with a cross-encoder.

    `relevance` is the raw sigmoid probability (used for confidence thresholds); `score` adds an
    optional small metadata prior (year/recency) used only for ordering.
    """

    def __init__(
        self,
        model_name: str = settings.reranker_model,
        device: Optional[str] = None,
        max_length: int = settings.reranker_max_length,
        use_fp16: bool = settings.use_fp16,
    ):
        self.model_name = model_name
        self.device = device or resolve_device()
        self.model = load_hf_model(
            CrossEncoder,
            model_name,
            device=self.device,
            max_length=max_length,
            activation_fn=torch.nn.Sigmoid(),
        )
        if use_fp16 and self.device.startswith("cuda"):
            self.model.model.half()

    def rerank(
        self,
        query: str,
        indices: List[int],
        metadata: List[Dict[str, Any]],
        prior_fn: Optional[Callable[[Dict[str, Any]], float]] = None,
    ) -> List[Dict[str, Any]]:
        """Score and sort candidate chunks by relevance without mutating inputs.

        Every index is scored. The caller sets the budget (HybridRetriever.get_top_k): a second limit
        here would cut the end of the list, which is where the reserved standing documents are.
        """
        candidates: List[Dict[str, Any]] = []
        seen_idx = set()
        for idx in indices:
            if idx in seen_idx or idx < 0 or idx >= len(metadata):
                continue
            seen_idx.add(idx)
            candidates.append(metadata[idx])
        if not candidates:
            return []

        pairs = [[query, _indexed_text(doc)] for doc in candidates]
        with torch.inference_mode():
            scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False, convert_to_numpy=True)

        reranked: List[Dict[str, Any]] = []
        for document, score in zip(candidates, scores):
            doc_copy = dict(document)
            relevance = float(score)
            doc_copy["relevance"] = relevance
            doc_copy["score"] = relevance + scaled_prior(prior_fn(document) if prior_fn else 0.0, relevance)
            reranked.append(doc_copy)

        reranked.sort(key=lambda doc: doc["score"], reverse=True)
        return reranked
