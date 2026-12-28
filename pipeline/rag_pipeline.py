"""
End-to-end retrieval-first RAG pipeline with intent routing, tools, live official-site search,
streaming, hot index reload, and input/context/output guardrails.

Flow per question:
  1. Input guardrails (unsafe / PII / injection / architecture probes / topic).
  2. Intent routing: does the user want a file (download), a web page (navigate), an answer
     (information) or a calculation? Pure file/page requests get a grounded list of official links
     without an LLM call; mixed requests get the links plus a written answer.
  3. Follow-up resolution: short or pronoun-led questions are searched together with the previous
     user question (no extra LLM call).
  4. Retrieval: hybrid dense+BM25 -> cross-encoder rerank -> diverse, numbered passages.
  5. If evidence is weak, or the question asks for the latest information, a live search restricted
     to the official website adds numbered web passages (this also covers documents uploaded after
     the last index refresh).
  6. One streamed LLM answer that cites passages as [n]; tools stay available.
  7. Output guardrails (leakage, PII, official-links-only) on every streamed line and on the final
     answer; cited passages become the response's sources.

The knowledge base (index, metadata, downloads, navigation) is an immutable snapshot that can be
swapped while serving (`reload_knowledge_base`). Each request uses the snapshot it started with.
"""

import json
import logging
import os
import pickle
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import unquote, urlparse

from config import (
    FAISS_INDEX_PATH,
    FILE_URLS_PATH,
    INDEX_INFO_PATH,
    METADATA_PATH,
    NAVIGATION_PATH,
    settings,
)
from generation.prompts import build_rag_messages
from guardrails.links import enforce_official_links, is_official_url
from guardrails.policy import is_greeting_or_meta
from guardrails.service import GuardrailManager
from pipeline.answer_cache import AnswerCache
from pipeline.context_builder import ContextBuilder
from retrieval.intent import RoutedIntent, route_intent
from schemas.chat import ChatRequest, ChatResponse, ChatTurn, DownloadItem, ToolExecutionTrace
from tools.academic_tools import EducationalToolkit, RequestContext

logger = logging.getLogger(__name__)

_GREETING_RESPONSE = (
    "Hello! I am the **NIT Kurukshetra AI Assistant**.\n\n"
    "I can help you with:\n"
    "- **Academic Calendar & Holidays**\n"
    "- **Syllabus, Exams & Attendance Rules**\n"
    "- **Admissions, Fee Structure & Scholarships**\n"
    "- **Training & Placements**\n"
    "- **Hostels, Library & Campus Facilities**\n"
    "- **Board of Governors / Senate decisions**\n"
    "- **Official PDF Downloads & Website Navigation**\n"
    "- **Attendance Eligibility & CGPA Calculations**\n\n"
    "What would you like to know about NIT Kurukshetra?"
)

_UNAVAILABLE_INFO_MSG = (
    "I could not find reliable information for your question in the available "
    "official NIT Kurukshetra documents. Please check the official website at https://nitkkr.ac.in."
)

_FOLLOWUP_RE = re.compile(
    r"(?i)^(?:and|also|what\s+about|how\s+about|ok(?:ay)?|then|so|for)\b|"
    r"\b(?:it|its|this|that|these|those|they|them|their|there|same|above|previous)\b"
)
_SUGGESTION_MIN_SCORE = 2.5  # a title word matched the question, not just loose string similarity
_MEETING_RECORD_RE = re.compile(r"(?i)senate|\bbog\b|board[-_ ]of[-_ ]governors|agenda|minutes")
_MEETING_RECORD_NOTE = (
    "*Note: this is based on Senate/Board meeting records, which may have been revised since. Please confirm "
    "with the current academic regulations or the Dean (Academic) office.*"
)
_CITATION_RE = re.compile(r"\[(\d{1,3})\]")
# Some models cite as 【1†L1-L4】 or 【source 2】; the UI expects [n].
_ALT_CITATION_RE = re.compile(r"【[^】\d]{0,20}(\d{1,3})(?:†[^】]*)?】")
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")


def normalize_citations(text: str) -> str:
    return _ALT_CITATION_RE.sub(r"[\1]", text or "")


def _md_escape(text: str) -> str:
    """Escape markdown control characters in titles that come from crawled web content."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def read_index_version() -> str:
    """Version of the on-disk index: the manifest's build time, else the index file's mtime."""
    try:
        if INDEX_INFO_PATH.exists():
            info = json.loads(INDEX_INFO_PATH.read_text(encoding="utf-8"))
            if info.get("built_at"):
                return str(info["built_at"])
        if FAISS_INDEX_PATH.exists():
            return f"mtime:{int(FAISS_INDEX_PATH.stat().st_mtime)}"
    except (OSError, json.JSONDecodeError):
        pass
    return ""


class RAGPipeline:
    """Orchestrates guardrails, intent routing, retrieval, reranking, live site search, tools, and the LLM."""

    def __init__(self, llm=None, guardrails: Optional[GuardrailManager] = None, load_models: bool = True, web_search=None):
        self.guardrails = guardrails or GuardrailManager()
        if llm is None:
            from generation.llm import GroqLLM

            llm = GroqLLM()
        self.llm = llm
        self.context_builder = ContextBuilder(
            max_source_per_file=settings.max_source_per_file,
            max_content_chunks=settings.max_content_chunks,
            min_text_length=settings.min_chunk_text_length,
        )
        if web_search is None and settings.web_search_enabled:
            from tools.web_search import OfficialWebSearch

            web_search = OfficialWebSearch()
        self._web_search = web_search
        self._load_models = load_models
        self._embedding_service = None
        self._reranker = None
        self._reload_lock = threading.Lock()
        self.load_error: str = ""
        self.answer_cache = AnswerCache(settings.answer_cache_ttl_seconds, settings.answer_cache_max_entries)

        # Public snapshot attributes (replaced together by `_install`).
        self.metadata: List[Dict[str, Any]] = []
        self.document_urls: List[Dict[str, Any]] = []
        self.navigation_pages: List[Dict[str, str]] = []
        self.knowledge_base_ready = False
        self.index_version = ""
        self.toolkit: EducationalToolkit
        self._install(self._build_snapshot())

    # ------------------------------------------------------------ knowledge base

    @staticmethod
    def _load_metadata() -> List[Dict[str, Any]]:
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "rb") as f:
                return pickle.load(f)
        return []

    @staticmethod
    def _add_document_url(document_urls: List[Dict[str, Any]], filename: str, url: str,
                          title: str = "", year: Optional[int] = None) -> None:
        if not is_official_url(url):
            return
        for existing in document_urls:
            if existing["url"] == url:
                if title and existing.get("title") in ("", existing["filename"]):
                    existing["title"] = title
                if year and not existing.get("year"):
                    existing["year"] = year
                return
        document_urls.append({"filename": filename, "url": url, "title": title or filename, "year": year})

    @classmethod
    def _load_document_urls_and_navigation(cls, metadata: List[Dict[str, Any]]):
        document_urls: List[Dict[str, Any]] = []
        navigation_pages: List[Dict[str, str]] = []
        # Best metadata first: chunk metadata carries anchor-derived titles and document years.
        seen_sources = set()
        for chunk in metadata:
            src, url = (chunk.get("source") or "").strip(), (chunk.get("url") or "").strip()
            if src and url and url.lower().endswith(".pdf") and src not in seen_sources:
                seen_sources.add(src)
                cls._add_document_url(document_urls, src, url, chunk.get("title") or src, chunk.get("year"))

        if FILE_URLS_PATH.exists():
            try:
                file_urls = json.loads(FILE_URLS_PATH.read_text(encoding="utf-8"))
                items = file_urls if isinstance(file_urls, list) else [{"filename": k, "url": v} for k, v in file_urls.items()]
                for item in items:
                    if item.get("filename") and item.get("url"):
                        cls._add_document_url(document_urls, item["filename"], item["url"], item.get("title") or item["filename"])
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read %s", FILE_URLS_PATH.name)

        if NAVIGATION_PATH.exists():
            try:
                nav_items = json.loads(NAVIGATION_PATH.read_text(encoding="utf-8"))
                seen_nav = set()
                for item in nav_items:
                    url = (item.get("url") or "").strip()
                    title = (item.get("title") or "").strip()
                    if not url or not is_official_url(url):
                        continue
                    path = urlparse(url).path
                    if path.lower().endswith(".pdf"):
                        filename = unquote(os.path.basename(path))
                        if filename:
                            cls._add_document_url(document_urls, filename, url, title or filename)
                        continue
                    if title and (url.lower(), title.lower()) not in seen_nav:
                        seen_nav.add((url.lower(), title.lower()))
                        parent_title = " ".join((item.get("parent_title") or "").split())
                        navigation_pages.append(
                            {
                                # Crawled "parents" are sometimes the site tagline paragraph, not a section name.
                                "parent_title": parent_title if len(parent_title) <= 80 else "",
                                "parent_url": (item.get("parent_url") or "").strip(),
                                "title": title,
                                "url": url,
                            }
                        )
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read %s", NAVIGATION_PATH.name)
        return document_urls, navigation_pages

    def _build_snapshot(self) -> Dict[str, Any]:
        """Load index + metadata + links from disk. Reuses already-loaded models. Never raises on bad data."""
        version = read_index_version()
        metadata = self._load_metadata()
        document_urls, navigation_pages = self._load_document_urls_and_navigation(metadata)
        hybrid = reranker = None
        ready = False
        error = ""
        if self._load_models and metadata and FAISS_INDEX_PATH.exists():
            try:
                from retrieval.bm25_retriever import BM25Retriever
                from retrieval.embeddings import EmbeddingService
                from retrieval.faiss_retriever import FAISSRetriever
                from retrieval.hybrid_retriever import HybridRetriever
                from retrieval.reranker import DocumentReranker

                if self._embedding_service is None:
                    self._embedding_service = EmbeddingService(model_name=settings.embedding_model)
                faiss_retriever = FAISSRetriever(
                    index_path=FAISS_INDEX_PATH,
                    metadata_path=METADATA_PATH,
                    embedding_service=self._embedding_service,
                    metadata=metadata,
                )
                hybrid = HybridRetriever(faiss_retriever, BM25Retriever(metadata), metadata)
                if self._reranker is None:
                    self._reranker = DocumentReranker(model_name=settings.reranker_model)
                reranker = self._reranker
                ready = True
            except Exception as exc:  # IndexMismatchError, corrupt files, missing model ...
                error = f"{type(exc).__name__}: {exc}"
                logger.error("Knowledge base not loaded; serving in degraded mode. %s", error)
                hybrid = reranker = None

        toolkit = EducationalToolkit(
            hybrid_retriever=hybrid,
            reranker=reranker,
            context_builder=self.context_builder,
            metadata=metadata,
            document_urls=document_urls,
            navigation_pages=navigation_pages,
            context_sanitizer=self.guardrails.sanitize_context,
            web_search=self._web_search,
        )
        return {
            "metadata": metadata,
            "document_urls": document_urls,
            "navigation_pages": navigation_pages,
            "ready": ready,
            "version": version,
            "toolkit": toolkit,
            "error": error,
        }

    def _install(self, snap: Dict[str, Any]) -> None:
        self.metadata = snap["metadata"]
        self.document_urls = snap["document_urls"]
        self.navigation_pages = snap["navigation_pages"]
        self.knowledge_base_ready = snap["ready"]
        self.load_error = snap["error"]
        self.toolkit = snap["toolkit"]  # single assignment: requests already running keep their snapshot
        self.index_version = snap["version"]  # after the toolkit; see the read order in `ask_stream`

    def reload_knowledge_base(self, force: bool = False) -> bool:
        """Swap in a newer on-disk index. Returns True when a new snapshot was installed.

        A failed load (for example an index being written right now) keeps the current snapshot.
        """
        with self._reload_lock:
            version = read_index_version()
            if not force and version == self.index_version:
                return False
            snap = self._build_snapshot()
            if self.knowledge_base_ready and not snap["ready"]:
                logger.error("New index failed to load (%s); keeping version %s", snap["error"], self.index_version)
                return False
            self._install(snap)
            self.answer_cache.clear()  # entries are keyed by version; drop the old ones to free memory
            logger.info("Knowledge base reloaded: version=%s chunks=%d", self.index_version, len(self.metadata))
            return True

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def retrieval_query(question: str, history: List[ChatTurn]) -> str:
        """Resolve follow-ups ("and for M.Tech?", "what about its fee?") against the previous question."""
        if not history:
            return question
        last_user = next((t.content for t in reversed(history) if t.role == "user"), "")
        if last_user and (len(question.split()) <= 6 or _FOLLOWUP_RE.search(question)):
            return f"{last_user} {question}"
        return question

    @staticmethod
    def _cited_numbers(answer: str, valid: set) -> List[int]:
        out: List[int] = []
        for m in _CITATION_RE.finditer(answer or ""):
            n = int(m.group(1))
            if n in valid and n not in out:
                out.append(n)
        return out

    @staticmethod
    def _strip_invalid_citations(answer: str, valid: set) -> str:
        return _CITATION_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", answer or "")

    def _response(self, start: float, **kwargs: Any) -> ChatResponse:
        kwargs.setdefault("latency_ms", round((time.perf_counter() - start) * 1000.0, 2))
        return ChatResponse(**kwargs)

    @staticmethod
    def _web_pdfs(toolkit: EducationalToolkit, query: str) -> List[DownloadItem]:
        """Official PDFs found by live site search (covers files uploaded after the last index refresh)."""
        if toolkit.web_search is None:
            return []
        try:
            results = toolkit.web_search.search(f"{query} pdf", max_results=settings.web_search_max_results)
        except Exception:
            return []
        items = []
        for r in results or []:
            url = str(r.get("url", ""))
            if url.lower().split("?")[0].endswith(".pdf") and is_official_url(url):
                name = unquote(os.path.basename(urlparse(url).path)) or "document.pdf"
                items.append(DownloadItem(filename=name, url=url, title=r.get("title") or name, score=1.0))
        return items

    @staticmethod
    def _lookup_answer(routed: RoutedIntent, ctx: RequestContext) -> str:
        """Grounded reply for pure file/page requests: only links that exist in the official index."""
        lines: List[str] = []
        if ctx.downloads:
            lines.append("Here are the official NIT Kurukshetra documents I found:\n")
            for i, d in enumerate(ctx.downloads[: settings.max_downloads], start=1):
                title = _md_escape(d.title or d.filename)
                lines.append(f"{i}. **{title}** — [Download]({d.url})")
        if routed.wants_download and not ctx.downloads:
            lines.append("I could not find a direct download for this in the official documents I have, "
                         "but these official pages should have it:\n")
        elif ctx.navigation:
            if lines:
                lines.append("")
            lines.append("You can find this on the official website:\n")
        if ctx.navigation:
            for i, n in enumerate(ctx.navigation[: settings.max_navigation_results], start=1):
                section = f" (in {_md_escape(n.parent_title)})" if n.parent_title else ""
                lines.append(f"{i}. **{_md_escape(n.title)}**{section} — [Open page]({n.url})")
        lines.append(
            "\nIf this is not the one you need, tell me the year, programme or department and I will narrow it down."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------ main API

    def ask_stream(
        self,
        question: str,
        history: Optional[List[ChatTurn]] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Answer a question, yielding events:
          {"type": "status", "text": ...}   progress hints for the UI
          {"type": "intent", ...}           what the assistant understood the user wants
          {"type": "token", "text": ...}    guarded answer text as it is generated
          {"type": "replace", "text": ...}  replace everything streamed so far (output guardrail)
          {"type": "final", "response": ChatResponse}
        """
        start = time.perf_counter()
        # Version first, toolkit second (`_install` writes them in the opposite order): a reload in between
        # can never file an answer from the old index under the new version in the answer cache.
        index_version = self.index_version
        toolkit = self.toolkit  # this request's knowledge-base snapshot
        req = ChatRequest(question=question, history=history or [], session_id=session_id)
        standalone = not req.history
        chat_history = self.guardrails.sanitize_history(req.history)

        decision = self.guardrails.check_input(req.question, history=chat_history)
        pii_redacted = bool(decision.pii_detected)
        if not decision.allowed:
            yield {"type": "final", "response": self._response(
                start, answer=decision.blocked_reason or _UNAVAILABLE_INFO_MSG, guardrail_status=decision.category,
                blocked=True, pii_redacted=pii_redacted, confidence=0.0)}
            return

        safe_question = decision.redacted_text
        if is_greeting_or_meta(safe_question):
            yield {"type": "final", "response": self._response(
                start, answer=_GREETING_RESPONSE, guardrail_status="safe", pii_redacted=pii_redacted,
                confidence=1.0, intent="greeting")}
            return

        ctx = RequestContext()
        query = self.retrieval_query(safe_question, chat_history)
        routed = route_intent(safe_question)
        # Repeated standalone question against the same index: reuse the earlier answer (no LLM call).
        cacheable = standalone and not routed.wants_latest
        if cacheable:
            cached = self.answer_cache.get(safe_question, index_version)
            if cached is not None:
                yield {"type": "final", "response": cached.model_copy(update={
                    "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                    "pii_redacted": pii_redacted,
                })}
                return
        yield {
            "type": "intent",
            "intent": routed.primary,
            "wants_download": routed.wants_download,
            "wants_navigation": routed.wants_navigation,
            "wants_answer": routed.wants_answer,
        }
        logger.info("intent=%s signals=%s", routed.primary, ",".join(routed.signals))

        # 1) Files and pages the user asked for. In a mixed request ("when do exams start? also send the
        # calendar") only the clause naming the file/page is used, so the question part does not skew it.
        lookup = query
        if routed.lookup_query and routed.lookup_query != safe_question:
            lookup = routed.lookup_query
        lookup = lookup[:300]
        if routed.wants_download:
            yield {"type": "status", "text": routed.status_text() if routed.primary == "download" else "Finding the official document to download..."}
            _, items = toolkit.find_official_downloads({"query": lookup, "max_results": settings.max_downloads})
            if routed.wants_latest or not items:
                items = self._web_pdfs(toolkit, lookup) + list(items)
            ctx.add_downloads(items)
            ctx.traces.append(ToolExecutionTrace(
                tool_name="find_official_downloads", arguments={"query": lookup},
                result_count=len(items), status="ok" if items else "empty"))
        # No file matched: the official page that hosts it is the next best thing.
        if routed.wants_navigation or (routed.wants_download and not ctx.downloads):
            yield {"type": "status", "text": "Finding the official page on nitkkr.ac.in..."}
            _, nav = toolkit.navigate_institute_website({"query": lookup, "max_results": settings.max_navigation_results})
            ctx.add_navigation(nav)
            ctx.traces.append(ToolExecutionTrace(
                tool_name="navigate_institute_website", arguments={"query": lookup},
                result_count=len(nav), status="ok" if nav else "empty"))

        # 2) Fast path: pure file/page request with results -> grounded links, no LLM call.
        if routed.is_lookup_only and (ctx.downloads or ctx.navigation):
            answer = self._lookup_answer(routed, ctx)
            final_decision = self.guardrails.check_output(answer)
            answer, _ = enforce_official_links(final_decision.redacted_text, known=ctx.known_urls)
            yield {"type": "final", "response": self._response(
                start,
                answer=answer,
                downloads=ctx.downloads[: settings.max_downloads],
                navigation=ctx.navigation[: settings.max_navigation_results],
                tools_used=ctx.traces,
                guardrail_status="safe",
                pii_redacted=pii_redacted,
                confidence=round(routed.confidence, 3),
                intent=routed.primary,
            )}
            return

        # 3) Document evidence.
        best = 0.0
        if toolkit.hybrid_retriever is not None:
            yield {"type": "status", "text": "Searching official documents..."}
            passages, best = toolkit.retrieve_passages(query, top_k=6)
            ctx.add_passages([p for p in passages if p.get("relevance", 0.0) >= settings.confidence_threshold * 0.5])
            ctx.traces.append(ToolExecutionTrace(
                tool_name="search_academic_docs", arguments={"query": query}, result_count=len(passages),
                status="ok" if passages else "empty"))

        # 4) Live official-website search when evidence is weak or freshness is requested.
        needs_web = best < settings.confidence_threshold or routed.wants_latest
        if needs_web and toolkit.web_search is not None:
            yield {"type": "status", "text": "Checking the official website for the latest information..."}
            web = toolkit.search_web(query, max_results=settings.web_search_max_results)
            ctx.add_passages(web[:4])
            ctx.traces.append(ToolExecutionTrace(
                tool_name="search_official_website", arguments={"query": query}, result_count=len(web),
                status="ok" if web else "empty"))

        notes: List[str] = []
        if not ctx.passages:
            notes.append("No relevant official evidence was found. Do not guess; say so and, if useful, use a tool.")
        elif ctx.best_relevance < settings.confidence_threshold:
            notes.append("The passages have low relevance and may not answer the question; only use what clearly applies.")
        if routed.wants_latest:
            notes.append("The user wants current information: prefer the newest dated passage and state its date.")
        if ctx.downloads:
            notes.append("Official download links matching the request are shown to the user as buttons below your answer; "
                         "mention that briefly and never invent URLs.")
        elif routed.wants_download:
            notes.append("No downloadable file matching the request was found. Say so plainly. Never present a different "
                         "document (for example meeting minutes or an agenda) as the requested file.")
        if ctx.navigation:
            notes.append("Official web page links are shown to the user as buttons below your answer; mention that briefly.")
        if routed.primary == "calculator":
            notes.append("The user wants a calculation: use the calculator tool with the numbers they gave.")

        context = "\n\n".join(self.context_builder.format_passages([p], start=p["n"]) for p in ctx.passages)
        messages = build_rag_messages(
            question=safe_question, context=context, history=chat_history,
            max_history_turns=settings.max_history_turns, note=" ".join(notes),
        )

        # 5) Generate (streamed) with tools available.
        yield {"type": "status", "text": "Writing the answer..."}
        buffer = ""
        leaked = False
        answer = ""
        for event in self.llm.stream_with_tools(
            messages=messages,
            tools=toolkit.get_openai_tool_schemas(),
            tool_executor=lambda name, args: toolkit.execute_tool(name, args, ctx),
            max_rounds=2,
        ):
            if event["type"] == "tool":
                ctx.traces.append(event["trace"])
                buffer = ""  # text before a tool call is a preamble; drop it
                yield {"type": "replace", "text": ""}
                yield {"type": "status", "text": "Looking up more information..."}
            elif event["type"] == "tool_reset":
                buffer = ""  # a partial answer was abandoned; the model starts again
                yield {"type": "replace", "text": ""}
            elif event["type"] == "token" and not leaked:
                buffer += event["text"]
                # Release text line by line (or every ~300 chars) after output checks.
                while "\n" in buffer or len(buffer) > 300:
                    cut = buffer.index("\n") + 1 if "\n" in buffer else len(buffer)
                    segment, buffer = normalize_citations(buffer[:cut]), buffer[cut:]
                    seg_decision = self.guardrails.check_output(segment)
                    if not seg_decision.allowed:
                        leaked = True
                        yield {"type": "replace", "text": seg_decision.blocked_reason or _UNAVAILABLE_INFO_MSG}
                        break
                    safe_segment, _ = enforce_official_links(seg_decision.redacted_text, known=ctx.known_urls)
                    yield {"type": "token", "text": safe_segment}
            elif event["type"] == "done":
                answer = event["text"]

        if buffer and not leaked:
            seg_decision = self.guardrails.check_output(normalize_citations(buffer))
            if seg_decision.allowed:
                yield {"type": "token", "text": enforce_official_links(seg_decision.redacted_text, known=ctx.known_urls)[0]}

        # 6) Finalize: citations, sources, final guardrails.
        valid = {p["n"] for p in ctx.passages}
        answer = self._strip_invalid_citations(normalize_citations(answer), valid).strip() or _UNAVAILABLE_INFO_MSG
        cited = self._cited_numbers(answer, valid)
        sources = ctx.source_items(cited) if cited else []
        if not cited and "could not find" not in answer.lower():
            sources = ctx.source_items()[:3]
        cited_rel = [float(p.get("relevance", 0.0)) for p in ctx.passages if p["n"] in cited]
        confidence = max(cited_rel) if cited_rel else ctx.best_relevance

        final_decision = self.guardrails.check_output(answer)
        if leaked or not final_decision.allowed:
            yield {"type": "final", "response": self._response(
                start, answer=final_decision.blocked_reason or _UNAVAILABLE_INFO_MSG, tools_used=ctx.traces,
                guardrail_status="output_leakage", blocked=True,
                pii_redacted=pii_redacted or bool(final_decision.pii_detected), confidence=0.0,
                intent=routed.primary)}
            return

        safe_answer, removed_links = enforce_official_links(final_decision.redacted_text, known=ctx.known_urls)
        if removed_links:
            logger.warning("Removed %d unverified link(s) from an answer", removed_links)

        cited_passages = [p for p in ctx.passages if p["n"] in cited]
        if cited_passages and all(_MEETING_RECORD_RE.search(str(p.get("source", ""))) for p in cited_passages):
            safe_answer = f"{safe_answer}\n\n{_MEETING_RECORD_NOTE}"

        # Nothing citable and nothing attached: suggest the closest official pages so the user has a next step.
        if not cited and not ctx.downloads and not ctx.navigation:
            _, suggestions = toolkit.navigate_institute_website({"query": query[:300], "max_results": 3})
            ctx.add_navigation([n for n in suggestions if n.score >= _SUGGESTION_MIN_SCORE])

        final = self._response(
            start,
            answer=safe_answer,
            sources=sources[: settings.max_sources],
            downloads=ctx.downloads[: settings.max_downloads],
            navigation=ctx.navigation[: settings.max_navigation_results],
            tools_used=ctx.traces,
            guardrail_status="safe",
            blocked=False,
            pii_redacted=pii_redacted or bool(final_decision.pii_detected),
            confidence=round(confidence, 3),
            intent=routed.primary,
        )
        # Cache only grounded answers: an answer without sources may be a transient failure.
        if cacheable and cited and not leaked:
            self.answer_cache.put(safe_question, index_version, final)
        yield {"type": "final", "response": final}

    def ask(
        self,
        question: str,
        history: Optional[List[ChatTurn]] = None,
        session_id: Optional[str] = None,
    ) -> ChatResponse:
        """Non-streaming API: run `ask_stream` to completion and return the final response."""
        final: Optional[ChatResponse] = None
        for event in self.ask_stream(question, history=history, session_id=session_id):
            if event["type"] == "final":
                final = event["response"]
        assert final is not None
        return final
