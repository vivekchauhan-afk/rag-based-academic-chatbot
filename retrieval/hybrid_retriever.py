"""
Hybrid dense (FAISS) + lexical (BM25) candidate retrieval with weighted Reciprocal Rank Fusion.

* The dense retriever gets the user's query unchanged — appending expansion terms blurs the
  embedding. Expansion terms (synonyms/abbreviations) are only given to BM25.
* Small, explicit metadata priors replace hand-tuned keyword boosts: a matching year, a
  matching document category, and — for "latest/current" questions — recency.
"""

import re
from collections import defaultdict
from datetime import date
from typing import Any, Dict, List, Optional

from config import settings
from retrieval.query_analysis import QueryIntent, analyze_query

_QUERY_EXPANSIONS: Dict[str, str] = {
    "calendar": "academic calendar semester schedule holiday dates",
    "syllabus": "course syllabus curriculum subjects units credits scheme",
    "attendance": "attendance minimum percentage detention debarred",
    "exam": "examination mid semester end semester datesheet",
    "exams": "examination mid semester end semester datesheet",
    "placement": "training placement recruitment package offers",
    "placements": "training placement recruitment package offers",
    "registration": "registration enrollment semester",
    "hostel": "hostel accommodation mess warden",
    "hostels": "hostel accommodation mess warden",
    "fee": "fee structure tuition payment",
    "fees": "fee structure tuition payment",
    "holiday": "holiday academic calendar",
    "holidays": "holiday academic calendar",
    "library": "central library books journals",
    "faculty": "faculty professor department",
    "result": "result grades cgpa sgpa",
    "cgpa": "cgpa sgpa grade point",
    "scholarship": "scholarship stipend fellowship",
    "admission": "admission josaa csab ccmt eligibility",
    "bog": "board of governors bog",
    "hod": "head of department hod",
    "director": "director institute",
    "t&p": "training placement",
    "tnp": "training placement",
}

_FESTIVALS = {
    "holi", "diwali", "deepawali", "ram navami", "eid", "bakrid", "christmas",
    "independence day", "republic day", "gandhi jayanti", "dussehra", "guru nanak",
}

# Fusion weights and prior sizes. RRF contributions are ~1/(60+rank) ≈ 0.016 at rank 0, so the
# priors are deliberately small: they reorder near-ties, they do not override relevance.
_DENSE_WEIGHT = 1.0
_SPARSE_WEIGHT = 0.8
_RRF_K = 60
_YEAR_PRIOR = 0.006
_CATEGORY_PRIOR = 0.003
_RECENCY_PRIOR = 0.008

# Source authority. About 70% of the index is BoG/Senate agenda and minutes: proposals and
# decisions from 2006 onward, many since superseded. For a rule or a fact ("grade points", "MCA
# intake") the current standing document (Handbook, Regulations, fee structure, calendar) is the
# answer, so it is preferred and meeting records are mildly demoted — unless the question is about
# the meetings themselves. Values are in RRF units (fusion) and reranker-probability units (rerank).
_MEETING_CATEGORIES = frozenset({"bog_agenda", "bog_minutes", "senate"})
_STANDING_TITLE_RE = re.compile(
    r"(?i)hand\s*book|\bregulations?\b|\bordinances?\b|fees?\s*str[uc]+ture|hostel\s+(?:charges|rules)|"
    r"academic\s+calend[ae]r"
)
_STANDING_CATEGORIES = frozenset({"fees", "calendar", "hostel"})
_STANDING_RRF = 0.004
_MEETING_RRF = -0.002
_STANDING_RERANK = 0.06
_MEETING_RERANK = -0.04
# Fee structures, calendars and hostel charges are reissued every year: prefer newer editions.
_EDITION_RECENCY_RERANK = 0.1
_EDITION_WINDOW_YEARS = 3
# Candidate slots reserved for standing documents found by a deeper search restricted to them.
_STANDING_SLOTS = 8
# Calendar and festival questions have many near-identical editions, so more candidates are reranked.
_CALENDAR_EXTRA_CANDIDATES = 10
_STANDING_DEPTH = 1500


class HybridRetriever:
    """Combines dense semantic search (FAISS) and lexical search (BM25) via weighted RRF."""

    def __init__(self, faiss_retriever, bm25_retriever, metadata: List[Dict[str, Any]]):
        self.faiss_retriever = faiss_retriever
        self.bm25_retriever = bm25_retriever
        self.metadata = metadata
        self.standing = {i for i, c in enumerate(metadata) if self.source_kind(c) == "standing"}
        years = [c.get("year") for c in metadata if isinstance(c.get("year"), int)]
        self.max_year = max(years) if years else date.today().year
        self.min_year = min(years) if years else self.max_year - 20

    def expand_query(self, query: str, category: Optional[str] = None) -> str:
        """Expand query (for BM25 only) using word-boundary matches and an optional category."""
        q_lower = query.lower().strip()
        extra_terms: List[str] = []
        for key, expansion in _QUERY_EXPANSIONS.items():
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", q_lower):
                extra_terms.append(expansion)
        if category and category != "all" and category in _QUERY_EXPANSIONS:
            extra_terms.append(_QUERY_EXPANSIONS[category])
        return f"{query} {' '.join(extra_terms)}" if extra_terms else query

    def is_festival_query(self, question: str) -> bool:
        q_lower = question.lower()
        return any(re.search(rf"\b{re.escape(f)}\b", q_lower) for f in _FESTIVALS)

    def get_top_k(self, question: str) -> int:
        """Candidate budget passed on to the reranker, which scores every candidate it is given."""
        wide = self.is_festival_query(question) or "calendar" in question.lower()
        return settings.rerank_candidates + (_CALENDAR_EXTRA_CANDIDATES if wide else 0)

    def recency(self, chunk: Dict[str, Any]) -> float:
        """0..1 recency of a chunk's document year within the corpus span (0.3 when unknown)."""
        year = chunk.get("year")
        if not isinstance(year, int):
            return 0.3
        span = max(self.max_year - self.min_year, 1)
        return max(0.0, min(1.0, (year - self.min_year) / span))

    @staticmethod
    def source_kind(chunk: Dict[str, Any]) -> str:
        """'meeting' (BoG/Senate record), 'standing' (current rule/fee/calendar document) or 'other'."""
        if chunk.get("category") in _MEETING_CATEGORIES:
            return "meeting"
        if _STANDING_TITLE_RE.search(str(chunk.get("title") or "")) or chunk.get("category") in _STANDING_CATEGORIES:
            return "standing"
        return "other"

    def authority(self, chunk: Dict[str, Any], intent: QueryIntent, standing: float, meeting: float) -> float:
        """Authority prior; zero when the user asks about BoG/Senate proceedings."""
        if intent.about_meetings:
            return 0.0
        kind = self.source_kind(chunk)
        return standing if kind == "standing" else meeting if kind == "meeting" else 0.0

    def edition_recency(self, chunk: Dict[str, Any]) -> float:
        """1 for this year's edition, falling to 0 three years back (fees, calendars are yearly)."""
        year = chunk.get("year")
        if not isinstance(year, int):
            return 0.0
        return max(0.0, 1.0 - (self.max_year - year) / _EDITION_WINDOW_YEARS)

    def prior(self, chunk: Dict[str, Any], intent: QueryIntent, category: Optional[str] = None) -> float:
        """Metadata prior in RRF units."""
        bonus = self.authority(chunk, intent, _STANDING_RRF, _MEETING_RRF)
        year = chunk.get("year")
        if isinstance(year, int) and year in intent.years:
            bonus += _YEAR_PRIOR
        cats = set(intent.categories)
        if category and category != "all":
            cats.add(category)
        if cats and chunk.get("category") in cats:
            bonus += _CATEGORY_PRIOR
        if intent.wants_latest:
            bonus += _RECENCY_PRIOR * self.recency(chunk)
        return bonus

    def rerank_prior(self, chunk: Dict[str, Any], intent: QueryIntent, category: Optional[str] = None) -> float:
        """Same priors expressed in reranker-probability units (applied after cross-encoding)."""
        bonus = self.authority(chunk, intent, _STANDING_RERANK, _MEETING_RERANK)
        if chunk.get("category") in _STANDING_CATEGORIES and not intent.years:
            bonus += _EDITION_RECENCY_RERANK * self.edition_recency(chunk)
        year = chunk.get("year")
        if isinstance(year, int) and year in intent.years:
            bonus += 0.05
        cats = set(intent.categories)
        if category and category != "all":
            cats.add(category)
        if cats and chunk.get("category") in cats:
            bonus += 0.02
        if intent.wants_latest:
            bonus += 0.12 * self.recency(chunk)
        return bonus

    def retrieve(
        self,
        question: str,
        category: Optional[str] = None,
        top_k: Optional[int] = None,
        intent: Optional[QueryIntent] = None,
    ) -> List[int]:
        """Return fused candidate indices (best first) for reranking."""
        intent = intent or analyze_query(question)
        budget = top_k or self.get_top_k(question)
        fetch_k = max(budget * 2, 60)
        tiered = _STANDING_SLOTS > 0 and bool(self.standing) and not intent.about_meetings
        depth = max(fetch_k, _STANDING_DEPTH) if tiered else fetch_k

        dense_all = self.faiss_retriever.search(question, depth)
        sparse_all = self.bm25_retriever.search(self.expand_query(question, category), depth)
        dense, sparse = dense_all[:fetch_k], sparse_all[:fetch_k]

        fusion = self._fuse(dense, sparse)
        for idx in list(fusion):
            if 0 <= idx < len(self.metadata):
                fusion[idx] += self.prior(self.metadata[idx], intent, category)

        ranked = sorted(fusion.items(), key=lambda item: item[1], reverse=True)
        result = [idx for idx, _ in ranked[:budget]]
        if not tiered:
            return result

        # Standing-document tier: the best Handbook/Regulations/fee/calendar chunks compete only
        # with each other, so hundreds of similar meeting-record passages cannot crowd them out of
        # the candidate list. They take reserved slots; the cross-encoder then decides.
        standing = self._fuse([i for i in dense_all if i in self.standing],
                              [i for i in sparse_all if i in self.standing])
        chosen = set(result)
        extras = [idx for idx, _ in sorted(standing.items(), key=lambda item: item[1], reverse=True)
                  if idx not in chosen][:min(_STANDING_SLOTS, budget // 2)]
        return result[: budget - len(extras)] + extras if extras else result

    @staticmethod
    def _fuse(dense: List[int], sparse: List[int]) -> Dict[int, float]:
        fusion: Dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(dense):
            fusion[idx] += _DENSE_WEIGHT / (_RRF_K + rank)
        for rank, idx in enumerate(sparse):
            fusion[idx] += _SPARSE_WEIGHT / (_RRF_K + rank)
        return fusion
