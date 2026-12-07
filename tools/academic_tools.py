"""Pydantic-validated tools for the NIT Kurukshetra AI Assistant."""

import json
import math
import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

from config import settings
from guardrails.links import normalize_url, urls_in
from pipeline.context_builder import ContextBuilder, passage_label
from retrieval.query_analysis import analyze_query, normalize_degrees, strip_institute_name
from schemas.chat import DownloadItem, NavigationResult, SourceItem, ToolExecutionTrace
from schemas.tools import (
    AttendanceCheckInput,
    AttendanceCheckOutput,
    CgpaConvertInput,
    CgpaConvertOutput,
    FindDownloadsInput,
    InstitutionalInfoInput,
    NavigateWebsiteInput,
    SearchDocsInput,
    SearchWebInput,
)


# Budget for one expanded table passage (~900 tokens).
_TABLE_EXPANSION_CHARS = 3600

# Question words and filler (English and romanized Hindi) that never identify a document or page.
_FILLER_WORDS = {
    "is", "are", "was", "were", "be", "what", "which", "how", "when", "who", "whom", "why", "there", "this",
    "that", "these", "those", "and", "or", "with", "about", "do", "does", "did", "my", "we", "our", "you",
    "your", "it", "its", "by", "from", "as", "tell", "know", "regarding", "details", "detail", "information",
    "info", "kindly", "pls", "plz", "can", "could", "would", "will", "shall", "should", "may", "us", "any",
    "kitna", "kitni", "kitne", "hai", "hain", "kya", "kab", "kaha", "kahan", "kaise", "ka", "ki", "ke", "ko",
    "se", "mein", "mujhe", "chahiye", "batao", "bataiye", "btao", "dikhao", "bhejo", "dena", "dedo", "wala",
    "wali", "hota", "hoti", "milega", "milegi",
}

_DOWNLOAD_STOP_WORDS = _FILLER_WORDS | {
    "give", "me", "the", "a", "an", "of", "for", "to", "in", "on", "at",
    "please", "download", "pdf", "document", "documents", "file", "files",
    "link", "links", "open", "get", "show", "find", "need", "want", "nit",
    "nitk", "nitkkr", "kurukshetra", "official", "latest", "current", "new", "send", "share",
    "page", "webpage", "website", "site", "portal", "where", "also", "provide", "forward",
}

_NAV_STOP_WORDS = _FILLER_WORDS | {
    "where", "i", "find", "navigate", "go", "to", "the", "a", "an", "at",
    "of", "for", "on", "in", "website", "webpage", "page", "portal", "link",
    "open", "nit", "nitk", "nitkkr", "kurukshetra", "please", "show", "me", "take", "section", "site",
    "send", "share", "give", "download", "pdf", "file", "document", "also", "get",
}

# Document-type words: matching only these ("form", "notice") says nothing about *which* document.
_GENERIC_DOC_WORDS = {
    "form", "notice", "circular", "notification", "list", "schedule", "report", "order", "office",
    "letter", "format", "application", "proforma", "copy", "annexure", "detail", "regarding",
}

# Results scoring below this fraction of the best match are noise ("statistics" workshop for
# "placement statistics").
_RELATIVE_SCORE_CUTOFF = 0.5

# Words the website uses interchangeably (including its own spelling "calender").
_SYNONYMS = {
    "fee": ("charge", "due", "payment"),
    "charge": ("fee",),
    "due": ("fee",),
    "calendar": ("calender",),
    "calender": ("calendar",),
    "timetable": ("schedule", "datesheet"),
    "schedule": ("timetable", "datesheet"),
    "datesheet": ("schedule", "timetable"),
    "placement": ("tnp", "training"),
    "result": ("results",),
    "syllabus": ("curriculum", "scheme"),
    "curriculum": ("syllabus",),
}


def _stem(token: str) -> str:
    """Tiny plural folding: hostels -> hostel, fees -> fee, facilities -> facility."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _word_set(text: str) -> Set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())}


@dataclass
class RequestContext:
    """Per-request evidence registry. Never shared between requests."""

    passages: List[Dict[str, Any]] = field(default_factory=list)
    downloads: List[DownloadItem] = field(default_factory=list)
    navigation: List[NavigationResult] = field(default_factory=list)
    best_relevance: float = 0.0
    traces: List[ToolExecutionTrace] = field(default_factory=list)
    # Normalized URLs seen in this request's evidence; answers may only link to these (or the home page).
    known_urls: Set[str] = field(default_factory=set)

    def remember_urls(self, *items: Any) -> None:
        for item in items:
            if not item:
                continue
            text = str(item)
            self.known_urls |= urls_in(text)
            direct = normalize_url(text) if "://" in text and " " not in text.strip() else ""
            if direct:
                self.known_urls.add(direct)

    def add_passages(self, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Number new passages [n] (continuing the request's numbering); dedupe by text."""
        known = {(p.get("source"), p.get("page"), (p.get("text") or "")[:200]) for p in self.passages}
        added = []
        for p in passages:
            key = (p.get("source"), p.get("page"), (p.get("text") or "")[:200])
            if key in known:
                existing = next(q for q in self.passages if (q.get("source"), q.get("page"), (q.get("text") or "")[:200]) == key)
                added.append(existing)
                continue
            numbered = dict(p)
            numbered["n"] = len(self.passages) + 1
            self.passages.append(numbered)
            known.add(key)
            added.append(numbered)
            self.best_relevance = max(self.best_relevance, float(p.get("relevance", 0.0)))
            self.remember_urls(p.get("url"), p.get("text"))
        return added

    def add_downloads(self, items: List[DownloadItem]) -> None:
        seen = {d.url for d in self.downloads}
        self.downloads.extend(d for d in items if d.url not in seen)
        self.remember_urls(*(d.url for d in items))

    def add_navigation(self, items: List[NavigationResult]) -> None:
        seen = {n.url for n in self.navigation}
        self.navigation.extend(n for n in items if n.url not in seen)
        self.remember_urls(*(n.url for n in items), *(n.parent_url for n in items))

    def source_items(self, cited: Optional[List[int]] = None) -> List[SourceItem]:
        """Citation list: cited passages in citation order, else all passages above threshold."""
        by_n = {p["n"]: p for p in self.passages}
        if cited:
            chosen = [by_n[n] for n in cited if n in by_n]
        else:
            chosen = [p for p in self.passages if float(p.get("relevance", 0.0)) >= settings.confidence_threshold]
        items = []
        for p in chosen:
            src = ContextBuilder.to_source(p)
            src["citation"] = p["n"]
            if p.get("origin") == "web":
                src["source"] = p.get("title") or p.get("url") or "Official website"
            items.append(SourceItem.model_validate(src))
        return items


class EducationalToolkit:
    """Encapsulates all educational tools callable by the LLM agent or API."""

    def __init__(
        self,
        hybrid_retriever,
        reranker,
        context_builder: ContextBuilder,
        metadata: List[Dict[str, Any]],
        document_urls: List[Dict[str, Any]],
        navigation_pages: List[Dict[str, str]],
        context_sanitizer=None,
        web_search=None,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.metadata = metadata
        self.document_urls = document_urls
        self.navigation_pages = navigation_pages
        self.context_sanitizer = context_sanitizer
        self.web_search = web_search
        self._model_lock = threading.Lock()  # GPU models are shared across request threads
        self._page_tables: Optional[Dict[Tuple[str, Any], List[int]]] = None

    # ------------------------------------------------------------------
    # Small-to-big: whole tables for the LLM
    # ------------------------------------------------------------------

    def _table_pieces(self) -> Dict[Tuple[str, Any], List[int]]:
        """(source, page) -> indices of that page's table chunks, in document order (built lazily)."""
        if self._page_tables is None:
            index: Dict[Tuple[str, Any], List[int]] = {}
            for idx, chunk in enumerate(self.metadata):
                if chunk.get("is_table"):
                    index.setdefault((chunk.get("source", ""), chunk.get("page", "")), []).append(idx)
            self._page_tables = index
        return self._page_tables

    def expand_table(self, passage: Dict[str, Any], max_chars: int = _TABLE_EXPANSION_CHARS) -> Dict[str, Any]:
        """
        Replace a table piece with the whole table on its page (up to `max_chars`).

        Tables are split into small pieces for retrieval, so the matching piece often lacks the
        row asked about or the caption that says which table it is (fee structures have one
        near-identical table per income group). Pieces nearest to the matched one are added
        first; repeated caption/header lines are kept once.
        """
        if not passage.get("is_table"):
            return passage
        pieces = self._table_pieces().get((passage.get("source", ""), passage.get("page", "")), [])
        ids = [self.metadata[i].get("id") for i in pieces]
        if len(pieces) < 2 or passage.get("id") not in ids:
            return passage
        centre = ids.index(passage.get("id"))
        order = sorted(range(len(pieces)), key=lambda k: (abs(k - centre), k))
        chosen, size = [], 0
        for k in order:
            length = len(self.metadata[pieces[k]].get("text", ""))
            if chosen and size + length > max_chars:
                continue
            chosen.append(k)
            size += length
        seen: Set[str] = set()
        lines: List[str] = []
        for k in sorted(chosen):
            for line in self.metadata[pieces[k]].get("text", "").splitlines():
                key = " ".join(line.split())
                if key and key not in seen:
                    seen.add(key)
                    lines.append(line)
        return {**passage, "text": "\n".join(lines), "expanded_pieces": len(chosen)}

    # ------------------------------------------------------------------
    # Tool Schemas exposed to the LLM
    # ------------------------------------------------------------------

    def get_openai_tool_schemas(self) -> List[Dict[str, Any]]:
        """Return OpenAI-compatible JSON schemas derived from Pydantic input models."""
        schemas = [
            ("search_academic_docs",
             "Search official NIT Kurukshetra documents (BoG/Senate papers, calendars, syllabi, placement "
             "statistics, fee structures, rules, crawled institute webpages). Use for additional or different "
             "evidence than already provided.", SearchDocsInput),
            ("search_official_website",
             "Live search of the official nitkkr.ac.in website for the newest notices, admissions updates, "
             "deadlines and announcements that may not be in the document archive.", SearchWebInput),
            ("find_official_downloads",
             "Find direct downloadable official PDFs, brochures, academic calendars, forms, notices, or "
             "examination schedules from NIT Kurukshetra.", FindDownloadsInput),
            ("navigate_institute_website",
             "Find the official webpage URL and section on nitkkr.ac.in for admissions, departments, portals, "
             "placements, administration, or facilities.", NavigateWebsiteInput),
            ("get_institute_quick_info",
             "Get verified institutional portal links and directory overview for NIT Kurukshetra topics like "
             "overview, admissions, academics, placements, hostels, library, or contact.", InstitutionalInfoInput),
            ("check_attendance_eligibility",
             "Calculate a student's current attendance percentage and how many classes they need to attend or "
             "can safely miss to meet a target percentage (default 75%).", AttendanceCheckInput),
            ("convert_cgpa_summary",
             "Summarize a student's CGPA on a 10.0 scale and compute approximate percentage when an explicit "
             "conversion factor is provided.", CgpaConvertInput),
        ]
        out = []
        for name, description, model in schemas:
            if name == "search_academic_docs" and self.hybrid_retriever is None:
                continue
            if name == "search_official_website" and self.web_search is None:
                continue
            out.append({"type": "function", "function": {"name": name, "description": description,
                                                         "parameters": model.model_json_schema()}})
        return out

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_passages(
        self, query: str, category: Optional[str] = None, top_k: int = 6
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Hybrid retrieval + cross-encoder rerank + diversity selection. Returns (passages, best relevance)."""
        if self.hybrid_retriever is None or self.reranker is None:
            return [], 0.0
        query = strip_institute_name(query)
        intent = analyze_query(query)
        cat = None if category in (None, "all") else category
        with self._model_lock:
            candidates = self.hybrid_retriever.retrieve(query, category=cat, intent=intent)
            if not candidates:
                return [], 0.0
            reranked = self.reranker.rerank(
                query,
                candidates,
                self.metadata,
                prior_fn=lambda chunk: self.hybrid_retriever.rerank_prior(chunk, intent, cat),
            )
        if not reranked:
            return [], 0.0
        best = max(float(d.get("relevance", 0.0)) for d in reranked)
        selected = self.context_builder.select(reranked, max_chunks=top_k)
        passages = []
        expanded_pages: Set[Tuple[str, Any]] = set()
        for p in selected:
            if p.get("is_table"):
                page_key = (p.get("source", ""), p.get("page", ""))
                if page_key in expanded_pages:
                    continue  # already included in full with an earlier piece of the same table
                expanded_pages.add(page_key)
                p = self.expand_table(p)
            p = dict(p)
            p["origin"] = "document"
            if self.context_sanitizer:
                p["text"] = self.context_sanitizer(p.get("text", "")).redacted_text
            passages.append(p)
        return passages, best

    def search_web(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Live official-website search, reranked with the same cross-encoder and filtered."""
        if self.web_search is None:
            return []
        try:
            results = self.web_search.search(query, max_results=max_results)
        except Exception:
            return []
        if not results:
            return []
        if self.reranker is not None:
            docs = [
                {**r, "header": f"{r.get('title', '')} | {r.get('doc_date', '')}".strip(" |"), "source": r.get("url", "")}
                for r in results
            ]
            with self._model_lock:
                scored = self.reranker.rerank(query, list(range(len(docs))), docs)
            results = [d for d in scored if d["relevance"] >= settings.confidence_threshold]
        for r in results:
            r["origin"] = "web"
            r.setdefault("source", r.get("url", ""))
            r["page"] = ""
            r["doc_type"] = "html"
            if self.context_sanitizer:
                r["text"] = self.context_sanitizer(r.get("text", "")).redacted_text
        return results

    @staticmethod
    def _passages_payload(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "n": p.get("n"),
                "label": passage_label(p),
                "url": p.get("url", ""),
                "relevance": round(float(p.get("relevance", 0.0)), 3),
                "text": p.get("text", ""),
            }
            for p in passages
        ]

    def search_academic_docs(
        self, args: Dict[str, Any], ctx: Optional[RequestContext] = None
    ) -> Tuple[str, List[SourceItem], float, str]:
        """Tool: document search. Returns (payload_json, sources, best_relevance, numbered_context)."""
        parsed = SearchDocsInput.model_validate(args)
        passages, best = self.retrieve_passages(parsed.query, parsed.category, parsed.top_k)
        if ctx is not None:
            passages = ctx.add_passages(passages)
        else:
            passages = [dict(p, n=i) for i, p in enumerate(passages, start=1)]
        context = self.context_builder.format_passages(passages) if ctx is None else "\n\n".join(
            self.context_builder.format_passages([p], start=p["n"]) for p in passages
        )
        sources = [SourceItem.model_validate(dict(ContextBuilder.to_source(p), citation=p["n"])) for p in passages]
        payload = {
            "found": bool(passages),
            "top_relevance": round(best, 3),
            "confident": best >= settings.confidence_threshold,
            "passages": self._passages_payload(passages),
        }
        return json.dumps(payload, ensure_ascii=False), sources, best, context

    def search_official_website(self, args: Dict[str, Any], ctx: Optional[RequestContext] = None) -> Tuple[str, int]:
        parsed = SearchWebInput.model_validate(args)
        results = self.search_web(parsed.query, parsed.max_results)
        if ctx is not None:
            results = ctx.add_passages(results)
        else:
            results = [dict(r, n=i) for i, r in enumerate(results, start=1)]
        payload = {"found": bool(results), "passages": self._passages_payload(results)}
        return json.dumps(payload, ensure_ascii=False), len(results)

    # ------------------------------------------------------------------
    # Downloads & navigation
    # ------------------------------------------------------------------

    def find_official_downloads(self, args: Dict[str, Any]) -> Tuple[str, List[DownloadItem]]:
        """Ranked search over official downloadable PDF/document URLs (newest first on ties)."""
        parsed = FindDownloadsInput.model_validate(args)
        intent = analyze_query(parsed.query)
        tokens = [
            _stem(tok)
            for tok in re.findall(r"[a-z0-9]+", normalize_degrees(parsed.query).lower())
            if tok not in _DOWNLOAD_STOP_WORDS and len(tok) >= 2
        ]

        def year_of(doc: Dict[str, Any]) -> int:
            y = doc.get("year")
            return y if isinstance(y, int) else 0

        if not tokens:
            ranked = sorted(self.document_urls, key=year_of, reverse=True)
            sample = [
                DownloadItem(filename=doc.get("filename", ""), url=doc.get("url", ""),
                             title=doc.get("title", doc.get("filename", "")), score=0.1)
                for doc in ranked[: parsed.max_results]
                if doc.get("filename") and doc.get("url")
            ]
            return json.dumps([d.model_dump() for d in sample], ensure_ascii=False), sample

        aliases = {
            "academic": "acad", "calendar": "cal", "examination": "exam", "semester": "sem",
            "placement": "tnp", "department": "dept",
        }
        expanded_tokens = list(tokens)
        for tok in tokens:
            for alias in (aliases.get(tok), *_SYNONYMS.get(tok, ())):
                if alias and alias not in expanded_tokens:
                    expanded_tokens.append(alias)

        # Words that say *which* document ("ragging", "calendar"), with their aliases and synonyms.
        distinctive = {t for t in tokens if t not in _GENERIC_DOC_WORDS}
        for tok in list(distinctive):
            distinctive.update(a for a in (aliases.get(tok), *_SYNONYMS.get(tok, ())) if a)

        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for doc in self.document_urls:
            filename, title, url = doc.get("filename", ""), doc.get("title", ""), doc.get("url", "")
            if not filename or not url:
                continue
            camel_split = re.sub(r"([a-z])([A-Z])", r"\1 \2", normalize_degrees(f"{filename} {title}"))
            haystack = camel_split.lower().replace("_", " ").replace("-", " ")
            haystack_tokens = _word_set(haystack)

            # A file that matches only "form" or "notice" is not the file that was asked for.
            if distinctive and not any(
                t in haystack_tokens or (len(t) >= 4 and t in haystack) for t in distinctive
            ):
                continue

            score = 0.0
            for tok in tokens:
                if tok in haystack_tokens:
                    score += 2.0
                elif len(tok) >= 4 and tok in haystack:
                    score += 1.0
            for alias_tok in expanded_tokens:
                if alias_tok not in tokens and alias_tok in haystack_tokens:
                    score += 1.5
            if score > 0:
                if " ".join(tokens) in haystack:
                    score += 2.0
                if intent.years and year_of(doc) in intent.years:
                    score += 3.0
                scored.append((score, year_of(doc), doc))

        # Highest match first; among equal matches prefer the newest document. Weak tail matches are dropped.
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if scored:
            floor = scored[0][0] * _RELATIVE_SCORE_CUTOFF
            scored = [item for item in scored if item[0] >= floor]

        results: List[DownloadItem] = []
        seen_urls = set()
        for score, _, doc in scored:
            url = doc["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(DownloadItem(filename=doc["filename"], url=url,
                                        title=doc.get("title", doc["filename"]), score=round(score, 2)))
            if len(results) >= parsed.max_results:
                break
        return json.dumps([d.model_dump() for d in results], ensure_ascii=False), results

    def navigate_institute_website(self, args: Dict[str, Any]) -> Tuple[str, List[NavigationResult]]:
        """Ranked search over crawled official NITK webpages (`navigation.json`)."""
        parsed = NavigateWebsiteInput.model_validate(args)
        query_lower = parsed.query.lower().strip()
        tokens = [
            _stem(tok) for tok in re.findall(r"[a-z0-9]+", query_lower)
            if tok not in _NAV_STOP_WORDS and len(tok) >= 2
        ]
        # The meaningful part of the question ("where is the hostel page" -> "hostel"); comparing titles
        # against it, not the whole sentence, ranks the section page above notices that mention the word.
        core = " ".join(tokens)

        scored: List[Tuple[float, Dict[str, str]]] = []
        for page in self.navigation_pages:
            title, parent, url = page.get("title", ""), page.get("parent_title", ""), page.get("url", "")
            if not title or not url:
                continue
            title_l, parent_l, url_l = title.lower(), parent.lower(), url.lower()

            score = 0.0
            if query_lower in title_l:
                score += 4.0
            if tokens:
                title_tokens = _word_set(title_l)
                parent_tokens = _word_set(parent_l)
                matched = 0
                for tok in tokens:
                    if tok in title_tokens:
                        score += 2.0
                        matched += 1
                    elif any(syn in title_tokens for syn in _SYNONYMS.get(tok, ())):
                        score += 1.5
                        matched += 1
                    elif len(tok) >= 4 and tok in title_l:
                        score += 1.2
                    if tok in parent_tokens or (len(tok) >= 4 and tok in url_l):
                        score += 0.6
                if matched == 0 and score < 1.2:
                    continue  # nothing in the title relates to the question
                if " ".join(sorted(title_tokens)) == " ".join(sorted(set(tokens))):
                    score += 3.0  # the title is exactly what was asked for ("Hostels" for "hostel page")
            score += SequenceMatcher(None, core or query_lower, title_l).ratio() * 1.5
            if score >= 1.5:
                scored.append((score, page))

        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            floor = scored[0][0] * _RELATIVE_SCORE_CUTOFF
            scored = [item for item in scored if item[0] >= floor]
        results: List[NavigationResult] = []
        seen_urls, seen_titles = set(), set()
        for score, page in scored:
            url = page["url"]
            # The crawl records menu anchor text as titles, so one title can point at unrelated URLs;
            # keep the best-scoring page per title.
            title_key = " ".join(page["title"].lower().split())
            if url in seen_urls or title_key in seen_titles:
                continue
            seen_urls.add(url)
            seen_titles.add(title_key)
            results.append(NavigationResult(parent_title=page.get("parent_title", ""), parent_url=page.get("parent_url", ""),
                                            title=page["title"], url=url, score=round(score, 2)))
            if len(results) >= parsed.max_results:
                break
        return json.dumps([n.model_dump() for n in results], ensure_ascii=False), results

    def get_institute_quick_info(self, args: Dict[str, Any]) -> str:
        """Grounded quick links and institutional profile derived from config and navigation."""
        parsed = InstitutionalInfoInput.model_validate(args)
        topic_query_map = {
            "overview": "institute profile", "admissions": "admissions", "academics": "academic calendar syllabus",
            "placements": "training placement", "hostels": "hostel", "library": "central library", "contact": "contact",
        }
        _, nav_matches = self.navigate_institute_website(
            {"query": topic_query_map.get(parsed.topic, parsed.topic), "max_results": 4}
        )
        payload = {
            "institute": settings.college_name,
            "official_website": settings.college_website,
            "location": "Kurukshetra - 136119, Haryana, India",
            "topic": parsed.topic,
            "official_pages": [n.model_dump() for n in nav_matches],
        }
        return json.dumps(payload, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Calculators
    # ------------------------------------------------------------------

    @staticmethod
    def check_attendance_eligibility(args: Dict[str, Any]) -> str:
        """Compute current attendance percentage and classes needed/skippable."""
        parsed = AttendanceCheckInput.model_validate(args)
        attended = min(parsed.attended_classes, parsed.total_classes)
        total = parsed.total_classes
        req = parsed.required_percentage

        current_pct = round((attended / total) * 100.0, 2)
        meets = current_pct >= req

        classes_needed = 0
        if not meets:
            if req >= 100.0:
                classes_needed = 0 if attended == total else 9999
            else:
                # Solve (attended + x) / (total + x) >= req / 100
                classes_needed = max(0, math.ceil((req * total - 100.0 * attended) / (100.0 - req)))

        classes_can_miss = 0
        if meets and req > 0:
            # Solve attended / (total + y) >= req / 100 => y <= (100*attended - req*total) / req
            classes_can_miss = max(0, math.floor((100.0 * attended - req * total) / req))

        note = f"Current attendance is {current_pct:.2f}% ({attended}/{total}). " + (
            f"You meet the {req:.1f}% threshold and can miss up to {classes_can_miss} upcoming class(es)."
            if meets
            else f"You need to attend {classes_needed} consecutive class(es) to reach {req:.1f}%."
        )
        return AttendanceCheckOutput(
            current_percentage=current_pct,
            required_percentage=req,
            meets_requirement=meets,
            classes_needed_to_reach_target=classes_needed,
            classes_can_miss_safely=classes_can_miss,
            note=note,
        ).model_dump_json()

    @staticmethod
    def convert_cgpa_summary(args: Dict[str, Any]) -> str:
        """Compute CGPA summary and approximate percentage when conversion factor is supplied."""
        parsed = CgpaConvertInput.model_validate(args)
        if parsed.conversion_factor is not None:
            pct = round(parsed.cgpa * parsed.conversion_factor, 2)
            formula = f"CGPA * {parsed.conversion_factor}"
            note = (
                f"Using multiplier {parsed.conversion_factor}, CGPA {parsed.cgpa:.2f} corresponds to {pct:.2f}%. "
                "Confirm the applicable batch ordinance/circular on nitkkr.ac.in."
            )
        else:
            pct = None
            formula = "No institute-specific multiplier provided"
            note = (
                f"CGPA is {parsed.cgpa:.2f} on a 10.0 scale. Conversion formulas depend on the applicable "
                "NIT Kurukshetra academic ordinance/batch rule."
            )
        return CgpaConvertOutput(cgpa=parsed.cgpa, approximate_percentage=pct, formula_used=formula, note=note).model_dump_json()

    # ------------------------------------------------------------------
    # Unified dispatcher for the LLM tool loop
    # ------------------------------------------------------------------

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any], ctx: RequestContext) -> Tuple[str, int, str]:
        """Validate arguments, run a tool safely, and record artifacts (and the URLs it returned) on the context."""
        payload, count, status = self._execute_tool(tool_name, arguments, ctx)
        ctx.remember_urls(payload)
        return payload, count, status

    def _execute_tool(self, tool_name: str, arguments: Dict[str, Any], ctx: RequestContext) -> Tuple[str, int, str]:
        try:
            if tool_name == "search_academic_docs":
                payload, sources, _, _ = self.search_academic_docs(arguments, ctx)
                return payload, len(sources), ("ok" if sources else "empty")
            if tool_name == "search_official_website":
                payload, count = self.search_official_website(arguments, ctx)
                return payload, count, ("ok" if count else "empty")
            if tool_name == "find_official_downloads":
                payload, downloads = self.find_official_downloads(arguments)
                ctx.add_downloads(downloads)
                return payload, len(downloads), ("ok" if downloads else "empty")
            if tool_name == "navigate_institute_website":
                payload, nav_items = self.navigate_institute_website(arguments)
                ctx.add_navigation(nav_items)
                return payload, len(nav_items), ("ok" if nav_items else "empty")
            if tool_name == "get_institute_quick_info":
                return self.get_institute_quick_info(arguments), 1, "ok"
            if tool_name == "check_attendance_eligibility":
                return self.check_attendance_eligibility(arguments), 1, "ok"
            if tool_name == "convert_cgpa_summary":
                return self.convert_cgpa_summary(arguments), 1, "ok"
            return json.dumps({"error": f"Unknown tool: {tool_name}"}), 0, "error"
        except Exception as exc:
            return json.dumps({"error": f"Tool execution failed: {type(exc).__name__}"}), 0, "error"
