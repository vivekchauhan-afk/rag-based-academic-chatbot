"""Structured logging, request IDs, security headers and request-size limits.

Access logs record method, path, status and latency only. Question text is never logged, because
questions can contain personal information.
"""

import contextvars
import json
import logging
import re
import time
import uuid
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from config import settings
from backend import metrics

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _init_sentry() -> None:
    """Initialise Sentry if SENTRY_DSN is set. Free Developer plan handles small production traffic.

    Imports are lazy so the backend starts without the optional dependency installed.
    """
    dsn = settings.sentry_dsn.get_secret_value().strip() if settings.sentry_dsn else ""
    if not dsn:
        return
    try:
        import sentry_sdk  # type: ignore
        from sentry_sdk.integrations.fastapi import FastApiIntegration  # type: ignore
        from sentry_sdk.integrations.starlette import StarletteIntegration  # type: ignore
    except Exception:
        logging.getLogger(__name__).warning("SENTRY_DSN is set but sentry-sdk is not installed; skipping error reporting.")
        return
    sentry_sdk.init(
        dsn=dsn,
        environment=settings.app_env,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        send_default_pii=False,  # questions can contain PII; never attach request bodies
        integrations=[StarletteIntegration(), FastApiIntegration()],
    )


def configure_logging() -> None:
    _init_sentry()
    handler = logging.StreamHandler()
    if settings.log_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"))
    handler.addFilter(_RequestIdFilter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    # Access logging is done by our middleware; silence uvicorn's duplicate access log.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    # HTTP client libraries log full request URLs at INFO, and the site-search URL contains the user's
    # question. Questions must never reach the logs, so only their warnings are kept.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request IDs, security headers, body-size limit and access logging."""

    def __init__(self, app, max_body_bytes: int):
        super().__init__(app)
        self.max_body_bytes = max_body_bytes
        self.log = logging.getLogger("access")

    async def dispatch(self, request: Request, call_next) -> Response:
        incoming: Optional[str] = request.headers.get("x-request-id")
        rid = incoming if incoming and _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        try:
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > self.max_body_bytes:
                response: Response = JSONResponse(status_code=413, content={"detail": "Request is too large."})
            else:
                response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            if request.url.path.startswith("/widget/"):
                # The widget script is embedded by the college website (another origin).
                response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
                response.headers.setdefault("Cache-Control", "public, max-age=300")
            else:
                response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
            if request.url.path.startswith("/api/"):
                response.headers["Cache-Control"] = "no-store"
            duration = time.perf_counter() - start
            # Use the route template (/api/conversations/{conversation_id}) so metrics are not
            # unbounded on dynamic ids. Falls back to the raw path on 404 / middleware errors.
            route = request.scope.get("route")
            path_template = getattr(route, "path", request.url.path)
            metrics.observe_http(request.method, path_template, response.status_code, duration)
            self.log.info(
                "%s %s %s %.1fms",
                request.method,
                request.url.path,
                response.status_code,
                duration * 1000,
            )
            return response
        finally:
            request_id_var.reset(token)
