"""
Prometheus-format metrics for the FastAPI backend.

Exposes `/metrics` so a Prometheus-compatible scraper (Grafana Cloud free tier, Prometheus,
Better Stack, etc.) can read request rates, latency, guardrail blocks and knowledge-base state
without any paid vendor SDK. All counters and histograms are free (prometheus-client, Apache 2.0).

The module imports lazily: if `prometheus_client` is not installed, the backend still starts and
the `/metrics` endpoint is simply not registered.
"""

from __future__ import annotations

import time
from typing import Optional

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    _PROMETHEUS_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _PROMETHEUS_AVAILABLE = False


# A private registry keeps our metrics independent of the default one, which matters when the
# test suite imports the module several times in one process.
_REGISTRY: Optional["CollectorRegistry"] = CollectorRegistry() if _PROMETHEUS_AVAILABLE else None


if _PROMETHEUS_AVAILABLE:
    # HTTP metrics labelled by method, path template and status family.
    REQUESTS = Counter(
        "assistant_http_requests_total",
        "HTTP requests handled by the assistant backend.",
        labelnames=("method", "path", "status"),
        registry=_REGISTRY,
    )
    REQUEST_LATENCY = Histogram(
        "assistant_http_request_duration_seconds",
        "HTTP request latency (seconds).",
        labelnames=("method", "path"),
        buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
        registry=_REGISTRY,
    )
    # Pipeline metrics: these are the ones an operator checks first when quality degrades.
    GUARDRAIL_BLOCKS = Counter(
        "assistant_guardrail_blocks_total",
        "Guardrail-blocked requests by category.",
        labelnames=("category",),
        registry=_REGISTRY,
    )
    PIPELINE_INTENT = Counter(
        "assistant_pipeline_intent_total",
        "Routed primary intent of answered questions.",
        labelnames=("intent",),
        registry=_REGISTRY,
    )
    PIPELINE_CONFIDENCE = Histogram(
        "assistant_pipeline_confidence",
        "Reranker-based confidence of returned answers.",
        buckets=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
        registry=_REGISTRY,
    )
    LLM_LATENCY = Histogram(
        "assistant_llm_duration_seconds",
        "End-to-end answer latency (seconds).",
        buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 45.0),
        registry=_REGISTRY,
    )
    KB_READY = Gauge(
        "assistant_knowledge_base_ready",
        "1 when the vector index is loaded and healthy.",
        registry=_REGISTRY,
    )
    ANSWER_CACHE = Gauge(
        "assistant_answer_cache",
        "Answer cache counters since process start (hits, misses) and current size (entries).",
        labelnames=("kind",),
        registry=_REGISTRY,
    )
    KB_CHUNKS = Gauge(
        "assistant_knowledge_base_chunks",
        "Number of indexed text chunks in the loaded snapshot.",
        registry=_REGISTRY,
    )


# ------------------------------------------------------------------ public helpers

def is_available() -> bool:
    """True when prometheus_client is installed and metrics are being recorded."""
    return _PROMETHEUS_AVAILABLE


def observe_http(method: str, path: str, status: int, duration_seconds: float) -> None:
    if not _PROMETHEUS_AVAILABLE:
        return
    status_family = f"{status // 100}xx"
    REQUESTS.labels(method=method, path=path, status=status_family).inc()
    REQUEST_LATENCY.labels(method=method, path=path).observe(max(0.0, float(duration_seconds)))


def observe_pipeline(*, intent: str, confidence: float, duration_seconds: float, blocked_category: Optional[str] = None) -> None:
    if not _PROMETHEUS_AVAILABLE:
        return
    PIPELINE_INTENT.labels(intent=intent or "unknown").inc()
    PIPELINE_CONFIDENCE.observe(max(0.0, min(1.0, float(confidence))))
    LLM_LATENCY.observe(max(0.0, float(duration_seconds)))
    if blocked_category:
        GUARDRAIL_BLOCKS.labels(category=blocked_category).inc()


def set_knowledge_base(ready: bool, chunks: int) -> None:
    if not _PROMETHEUS_AVAILABLE:
        return
    KB_READY.set(1 if ready else 0)
    KB_CHUNKS.set(max(0, int(chunks)))


def set_answer_cache(hits: int, misses: int, entries: int) -> None:
    if not _PROMETHEUS_AVAILABLE:
        return
    ANSWER_CACHE.labels(kind="hits").set(hits)
    ANSWER_CACHE.labels(kind="misses").set(misses)
    ANSWER_CACHE.labels(kind="entries").set(entries)


def render_metrics() -> tuple[bytes, str]:
    """Render the registry as Prometheus text format."""
    if not _PROMETHEUS_AVAILABLE:
        return b"# prometheus_client is not installed\n", "text/plain; version=0.0.4; charset=utf-8"
    return generate_latest(_REGISTRY), CONTENT_TYPE_LATEST


class _Stopwatch:
    """Tiny context manager that reports duration to a callback."""

    def __init__(self, on_stop):
        self._on_stop = on_stop

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._on_stop(time.perf_counter() - self._start)


def stopwatch(on_stop) -> _Stopwatch:
    return _Stopwatch(on_stop)
