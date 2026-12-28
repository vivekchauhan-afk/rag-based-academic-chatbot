"""FastAPI backend service for the NIT Kurukshetra AI Assistant (production configuration)."""

import json
import logging
import uuid
from pathlib import Path as FsPath
from contextlib import asynccontextmanager
from typing import Iterator, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import metrics
from backend.deps import current_owner, ip_rate_limit, owner_rate_limited, require_admin
from backend.identity import sign_owner
from backend.index_watcher import IndexWatcher
from backend.observability import RequestContextMiddleware, configure_logging
from backend.state import container, get_pipeline, get_store
from config import QUICK_QUESTIONS, UPDATES_PATH, settings
from schemas.chat import (
    ChatRequest,
    ChatResponse,
    DownloadItem,
    HealthResponse,
    NavigationResult,
    QuickQuestionsResponse,
)
from schemas.feedback import (
    ConversationSummary,
    FeedbackIn,
    FeedbackOut,
    FeedbackSummary,
    ReportIn,
    ReportOut,
    ReportRecord,
    ReportStatusIn,
    StoredMessage,
)
from schemas.tools import (
    AttendanceCheckInput,
    AttendanceCheckOutput,
    CgpaConvertInput,
    CgpaConvertOutput,
)
from guardrails.links import is_official_url
from tools.academic_tools import EducationalToolkit

configure_logging()
logger = logging.getLogger(__name__)

_ConversationId = Path(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
_PUBLIC_LIMIT = ip_rate_limit("public")
_LOOKUP_LIMIT = ip_rate_limit("lookup")
_SESSION_LIMIT = ip_rate_limit("session", "session_rate_limit_per_minute")
_WIDGET_DIR = FsPath(__file__).resolve().parent.parent / "widget"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate configuration, load the pipeline and database, apply retention, then serve."""
    settings.validate_production()
    container.store = get_store()
    container.pipeline = get_pipeline()
    metrics.set_knowledge_base(container.pipeline.knowledge_base_ready, len(container.pipeline.metadata))
    if settings.retention_days > 0:
        removed = container.store.purge_older_than(settings.retention_days)
        logger.info("Retention purge (%d days): %s", settings.retention_days, removed)

    def _reload_and_refresh_metrics() -> bool:
        swapped = container.pipeline.reload_knowledge_base()
        if swapped:
            metrics.set_knowledge_base(container.pipeline.knowledge_base_ready, len(container.pipeline.metadata))
        return swapped

    watcher = IndexWatcher(_reload_and_refresh_metrics, settings.index_reload_interval_seconds)
    watcher.start()
    logger.info("Backend ready (env=%s, auth=%s, kb=%s)", settings.app_env, settings.auth_mode,
                "ready" if container.pipeline.knowledge_base_ready else "degraded")
    yield
    watcher.stop()
    if container.store is not None:
        container.store.close()
    container.pipeline = None
    container.store = None


app = FastAPI(
    title=settings.app_title,
    description="Official academic & campus information backend for NIT Kurukshetra.",
    version="3.0.0",
    docs_url=None if settings.app_env == "production" else "/docs",
    redoc_url=None,
    openapi_url=None if settings.app_env == "production" else "/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_request_bytes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Admin-Token", "X-Owner-Id", "X-Owner-Signature", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


@app.exception_handler(Exception)
async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never expose stack traces, file paths or configuration details to clients."""
    logger.exception("Unhandled error in endpoint %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected service error occurred. Please try again in a moment."},
    )


# ------------------------------------------------------------------ health

@app.get("/health/live")
def health_live() -> dict:
    """Liveness: the process is up. Use for container restarts."""
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready() -> Response:
    """Readiness: the knowledge base and database are usable. Use to gate traffic."""
    ready = container.store is not None and bool(getattr(container.pipeline, "knowledge_base_ready", False))
    try:
        if ready:
            container.store.list_conversations("__probe__", limit=1)
    except Exception:
        ready = False
    status = 200 if ready else 503
    return JSONResponse(status_code=status, content={"status": "ready" if ready else "not_ready"})


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus-format metrics. Point Grafana Cloud (free tier) or Prometheus at this endpoint."""
    if not settings.metrics_enabled:
        raise HTTPException(status_code=404, detail="Not found.")
    cache = getattr(container.pipeline, "answer_cache", None)
    if cache is not None:
        metrics.set_answer_cache(cache.hits, cache.misses, len(cache))
    body, content_type = metrics.render_metrics()
    return Response(content=body, media_type=content_type)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Public readiness and knowledge-base counts without exposing internal architecture."""
    pipe = get_pipeline()
    version = str(getattr(pipe, "index_version", "") or "")
    return HealthResponse(
        status="ok" if pipe.knowledge_base_ready else "degraded",
        institute=settings.college_name,
        knowledge_base_ready=pipe.knowledge_base_ready,
        indexed_chunks=len(pipe.metadata),
        downloadable_files=len(pipe.document_urls),
        navigation_pages=len(pipe.navigation_pages),
        last_updated="" if version.startswith("mtime:") else version,
    )


@app.get("/api/updates", dependencies=[Depends(_PUBLIC_LIMIT)])
def recent_updates(limit: int = Query(default=10, ge=1, le=50)) -> dict:
    """Documents recently added or updated on the official website (from the refresh job)."""
    try:
        items = json.loads(UPDATES_PATH.read_text(encoding="utf-8")) if UPDATES_PATH.exists() else []
    except (OSError, json.JSONDecodeError):
        items = []
    safe = [
        {k: str(item.get(k, ""))[:300] for k in ("title", "url", "kind", "detected_at")}
        for item in items
        if isinstance(item, dict) and is_official_url(str(item.get("url", "")))
    ]
    return {"updates": safe[:limit]}


@app.get("/api/quick-questions", response_model=QuickQuestionsResponse, dependencies=[Depends(_PUBLIC_LIMIT)])
def quick_questions() -> QuickQuestionsResponse:
    return QuickQuestionsResponse(
        college_name=settings.college_name,
        college_website=settings.college_website,
        quick_questions=QUICK_QUESTIONS,
        topics=[
            "Academic Calendar",
            "Syllabus & Exams",
            "Admissions & Fees",
            "Placements",
            "Hostels & Campus",
            "Official Downloads",
            "Website Navigation",
        ],
    )


# ---------------------------------------------------------- website widget

@app.post("/api/session", dependencies=[Depends(_SESSION_LIMIT)])
def create_guest_session() -> dict:
    """Anonymous identity for the embeddable widget. Signed by the backend, so it cannot be forged;
    the browser keeps it in localStorage so history survives page reloads."""
    if not settings.public_widget_enabled:
        raise HTTPException(status_code=404, detail="Not found.")
    owner_id = "web-" + uuid.uuid4().hex
    return {"owner_id": owner_id, "signature": sign_owner(owner_id)}


if _WIDGET_DIR.is_dir():
    app.mount("/widget", StaticFiles(directory=str(_WIDGET_DIR)), name="widget")


# -------------------------------------------------------------------- chat

# Internal fields kept in storage for debugging but never sent to clients (they reveal the pipeline).
_PRIVATE_PAYLOAD_FIELDS = ("tools_used",)


def _public_payload(payload: dict) -> dict:
    return {k: v for k, v in (payload or {}).items() if k not in _PRIVATE_PAYLOAD_FIELDS}


def _public_message(row: dict) -> dict:
    return {**row, "payload": _public_payload(row.get("payload") or {})}


def _persist(owner: str, request: ChatRequest, response: ChatResponse) -> ChatResponse:
    """Store the exchange (with internal traces) and return the public response (without them).

    Storage failure never blocks the answer.
    """
    update: dict = {"tools_used": []}
    try:
        conversation_id, message_id = get_store().add_exchange(
            owner, request.conversation_id, request.question, response.model_dump()
        )
        update.update(conversation_id=conversation_id, message_id=message_id)
    except Exception:
        logger.exception("Could not persist chat exchange")
    if response.tools_used:
        logger.info("tools=%s", ",".join(f"{t.tool_name}:{t.status}:{t.result_count}" for t in response.tools_used))
    metrics.observe_pipeline(
        intent=response.intent or "unknown",
        confidence=response.confidence or 0.0,
        duration_seconds=(response.latency_ms or 0.0) / 1000.0,
        blocked_category=response.guardrail_status if response.blocked else None,
    )
    return response.model_copy(update=update)


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest, owner: str = Depends(owner_rate_limited)) -> ChatResponse:
    """Answer an institutional question with guardrails, tools, and verified sources."""
    response = get_pipeline().ask(
        question=request.question,
        history=request.history,
        session_id=request.session_id,
    )
    return _persist(owner, request, response)


def _ndjson_events(request: ChatRequest, owner: str) -> Iterator[bytes]:
    """Serialize pipeline events as NDJSON; never leak internal errors."""
    try:
        for event in get_pipeline().ask_stream(
            question=request.question,
            history=request.history,
            session_id=request.session_id,
        ):
            if event["type"] == "final":
                response = _persist(owner, request, event["response"])
                payload = {"type": "final", "response": response.model_dump()}
            else:
                payload = event
            yield (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    except Exception:
        logger.exception("Streaming chat failed")
        yield (json.dumps({"type": "error", "detail": "The service could not complete this answer. Please retry."}) + "\n").encode("utf-8")


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest, owner: str = Depends(owner_rate_limited)) -> StreamingResponse:
    """Stream an answer as NDJSON events: status, token, replace, final (ChatResponse)."""
    return StreamingResponse(
        _ndjson_events(request, owner),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ------------------------------------------------------------- conversations

@app.get("/api/conversations", response_model=List[ConversationSummary])
def list_conversations(
    owner: str = Depends(current_owner),
    limit: int = Query(default=50, ge=1, le=200),
) -> List[ConversationSummary]:
    return [ConversationSummary(**row) for row in get_store().list_conversations(owner, limit)]


@app.get("/api/conversations/{conversation_id}/messages", response_model=List[StoredMessage])
def conversation_messages(conversation_id: str = _ConversationId, owner: str = Depends(current_owner)) -> List[StoredMessage]:
    rows = get_store().get_messages(owner, conversation_id)
    if rows is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return [StoredMessage(**_public_message(row)) for row in rows]


@app.delete("/api/conversations/{conversation_id}", status_code=204, response_class=Response)
def delete_conversation(conversation_id: str = _ConversationId, owner: str = Depends(current_owner)) -> Response:
    if not get_store().delete_conversation(owner, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return Response(status_code=204)


# ----------------------------------------------------- feedback and reports

@app.post("/api/feedback", response_model=FeedbackOut, status_code=201)
def submit_feedback(payload: FeedbackIn, owner: str = Depends(owner_rate_limited)) -> FeedbackOut:
    store = get_store()
    if not store.assistant_message_owned(owner, payload.message_id):
        raise HTTPException(status_code=404, detail="Answer not found.")
    store.upsert_feedback(owner, payload.message_id, payload.rating, payload.reason, payload.comment)
    return FeedbackOut(message_id=payload.message_id, rating=payload.rating)


@app.post("/api/reports", response_model=ReportOut, status_code=201)
def submit_report(payload: ReportIn, owner: str = Depends(owner_rate_limited)) -> ReportOut:
    store = get_store()
    if payload.message_id is not None and not store.assistant_message_owned(owner, payload.message_id):
        raise HTTPException(status_code=404, detail="Answer not found.")
    report_id = store.add_report(owner, payload.message_id, payload.category, payload.description)
    logger.info("Report %s filed (category=%s)", report_id, payload.category)
    return ReportOut(id=report_id)


# ------------------------------------------------------- privacy (per user)

@app.get("/api/me/export")
def export_my_data(owner: str = Depends(current_owner)) -> dict:
    """Everything stored for the caller: conversations with messages, as JSON."""
    store = get_store()
    conversations = []
    for conv in store.list_conversations(owner, limit=10_000):
        messages = [_public_message(m) for m in store.get_messages(owner, conv["id"]) or []]
        conversations.append({**conv, "messages": messages})
    return {"owner_export": True, "conversations": conversations}


@app.delete("/api/me/data", status_code=200)
def erase_my_data(owner: str = Depends(current_owner)) -> dict:
    """Erase all conversations, feedback and reports linked to the caller."""
    removed = get_store().delete_owner_data(owner)
    logger.info("Owner data erased: %s", removed)
    return {"erased": removed}


# ----------------------------------------------------------- admin review

@app.get("/api/admin/reports", response_model=List[ReportRecord], dependencies=[Depends(require_admin)])
def admin_list_reports(
    status: Optional[str] = Query(default=None, pattern="^(open|reviewing|resolved|dismissed)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> List[ReportRecord]:
    return [ReportRecord(**row) for row in get_store().list_reports(status, limit)]


@app.patch("/api/admin/reports/{report_id}", dependencies=[Depends(require_admin)])
def admin_update_report(report_id: int, payload: ReportStatusIn) -> dict:
    if not get_store().set_report_status(report_id, payload.status):
        raise HTTPException(status_code=404, detail="Report not found.")
    return {"id": report_id, "status": payload.status}


@app.post("/api/admin/reload-index", dependencies=[Depends(require_admin)])
def admin_reload_index() -> dict:
    """Load a refreshed index now instead of waiting for the watcher."""
    pipe = get_pipeline()
    swapped = pipe.reload_knowledge_base(force=True)
    return {"reloaded": swapped, "ready": pipe.knowledge_base_ready, "chunks": len(pipe.metadata)}


@app.get("/api/admin/feedback/summary", response_model=FeedbackSummary, dependencies=[Depends(require_admin)])
def admin_feedback_summary() -> FeedbackSummary:
    return FeedbackSummary(**get_store().feedback_summary())


# ---------------------------------------------------------- lookups & tools

@app.get("/api/downloads/search", response_model=List[DownloadItem], dependencies=[Depends(_LOOKUP_LIMIT)])
def search_downloads(
    q: str = Query(..., min_length=2, max_length=200),
    limit: int = Query(default=5, ge=1, le=10),
) -> List[DownloadItem]:
    pipe = get_pipeline()
    guard = pipe.guardrails.check_input(q)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail=guard.blocked_reason)
    _, items = pipe.toolkit.find_official_downloads({"query": guard.redacted_text, "max_results": limit})
    return items


@app.get("/api/navigation/search", response_model=List[NavigationResult], dependencies=[Depends(_LOOKUP_LIMIT)])
def search_navigation(
    q: str = Query(..., min_length=2, max_length=200),
    limit: int = Query(default=5, ge=1, le=10),
) -> List[NavigationResult]:
    pipe = get_pipeline()
    guard = pipe.guardrails.check_input(q)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail=guard.blocked_reason)
    _, items = pipe.toolkit.navigate_institute_website({"query": guard.redacted_text, "max_results": limit})
    return items


@app.post("/api/tools/attendance", response_model=AttendanceCheckOutput, dependencies=[Depends(_LOOKUP_LIMIT)])
def attendance_tool(payload: AttendanceCheckInput) -> AttendanceCheckOutput:
    result_json = EducationalToolkit.check_attendance_eligibility(payload.model_dump())
    return AttendanceCheckOutput.model_validate_json(result_json)


@app.post("/api/tools/cgpa", response_model=CgpaConvertOutput, dependencies=[Depends(_LOOKUP_LIMIT)])
def cgpa_tool(payload: CgpaConvertInput) -> CgpaConvertOutput:
    result_json = EducationalToolkit.convert_cgpa_summary(payload.model_dump())
    return CgpaConvertOutput.model_validate_json(result_json)
