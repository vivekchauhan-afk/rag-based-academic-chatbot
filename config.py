"""
Centralized, Pydantic-validated configuration for the NIT Kurukshetra AI Assistant.

Secrets (such as GROQ_API_KEY) are loaded exclusively from environment variables
or the local `.env` file and never hardcoded in source control.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


class AppSettings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Institute metadata
    app_title: str = "NIT Kurukshetra AI Assistant"
    app_subtitle: str = "Verified Campus Assistant"
    page_icon: str = "🎓"
    layout: str = "wide"
    sidebar_state: str = "expanded"

    college_name: str = "National Institute of Technology Kurukshetra"
    college_short_name: str = "NIT Kurukshetra"
    college_website: str = "https://nitkkr.ac.in"
    department: str = "Department of Computer Engineering"

    # Groq LLM & Guardrail models
    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_fast_model: str = Field(default="openai/gpt-oss-20b")
    groq_prompt_guard_model: str = Field(default="meta-llama/llama-prompt-guard-2-86m")
    groq_safeguard_model: str = Field(default="openai/gpt-oss-safeguard-20b")
    enable_model_guardrails: bool = Field(default=True)
    llm_temperature: float = Field(default=0.15, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=700, ge=64, le=4096)
    # Extra completion tokens reserved for hidden reasoning on reasoning models (gpt-oss).
    llm_reasoning_budget: int = Field(default=1024, ge=0, le=8192)
    # How hard reasoning models think before answering. Measured on this corpus: "medium" used ~1.8x the
    # completion tokens of "low" without a better judge score, so "low" is the default.
    llm_reasoning_effort: Literal["low", "medium", "high"] = Field(default="low")
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)

    # Retrieval & Reranker
    # bge-m3: multilingual (English + Hindi), 8k-token window. bge-reranker-v2-m3: multilingual
    # cross-encoder whose sigmoid score is a 0..1 relevance probability.
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    model_device: str = Field(default="auto", description="auto | cuda | cpu")
    use_fp16: bool = Field(default=True, description="Half precision on CUDA (ignored on CPU).")
    embedding_max_seq_length: int = Field(default=1024, ge=128, le=8192)
    reranker_max_length: int = Field(default=512, ge=128, le=2048)
    rerank_candidates: int = Field(default=30, ge=5, le=100)
    # Minimum reranker relevance probability (0..1) for a passage to count as evidence.
    confidence_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    chunk_max_tokens: int = Field(default=320, ge=64, le=1024)
    chunk_overlap_tokens: int = Field(default=48, ge=0, le=256)
    max_history_turns: int = Field(default=6, ge=0, le=20)
    max_sources: int = Field(default=6, ge=1, le=12)
    max_downloads: int = Field(default=5, ge=1, le=15)
    max_navigation_results: int = Field(default=3, ge=1, le=10)
    max_source_per_file: int = Field(default=3, ge=1, le=10)
    max_content_chunks: int = Field(default=8, ge=1, le=20)
    min_chunk_text_length: int = Field(default=60, ge=10, le=500)

    # Live web search restricted to official domains (Tavily, with the site's own search
    # RSS feed as a key-less fallback).
    tavily_api_key: SecretStr = Field(default=SecretStr(""))
    web_search_enabled: bool = Field(default=True)
    web_search_domains: List[str] = Field(default_factory=lambda: ["nitkkr.ac.in"])
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=12.0, ge=2.0, le=60.0)
    web_search_cache_ttl_seconds: int = Field(default=3600, ge=0, le=86400)

    # OCR for scanned PDF pages (GPU EasyOCR)
    ocr_dpi: int = Field(default=200, ge=100, le=400)
    ocr_languages: List[str] = Field(default_factory=lambda: ["en"])
    # One worker saturates a 6 GB laptop GPU; more workers spill VRAM into system RAM.
    ocr_workers: int = Field(default=1, ge=1, le=8)

    # Backend & Frontend HTTP configuration
    backend_host: str = "127.0.0.1"
    backend_port: int = Field(default=8000, ge=1, le=65535)
    backend_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: int = Field(default=60, ge=5, le=300)

    # Guardrail bounds
    max_question_length: int = Field(default=1500, ge=50, le=8000)

    # Production hardening
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"])
    # Requests per minute per client IP for chat, feedback and report endpoints.
    rate_limit_per_minute: int = Field(default=30, ge=1, le=6000)
    # Token for /api/admin/* review endpoints. Empty string disables the admin API entirely.
    admin_token: SecretStr = Field(default=SecretStr(""))
    log_level: str = Field(default="INFO")
    # "development" or "production". Production enforces secure configuration at startup.
    app_env: str = Field(default="development")
    # Identity: "oidc" (Streamlit st.login, campus SSO) or "guest" (per-browser-session identity).
    auth_mode: str = Field(default="guest")
    # Shared secret that signs the identity headers the frontend sends to the backend.
    frontend_signing_secret: SecretStr = Field(default=SecretStr(""))
    # Conversation, feedback and report retention in days (0 keeps everything).
    retention_days: int = Field(default=365, ge=0, le=3650)
    # Log lines as JSON (for log aggregators) or readable text (for local development).
    log_json: bool = Field(default=False)
    # Hard cap on question length accepted by the backend in bytes (guards against oversized bodies).
    max_request_bytes: int = Field(default=16_384, ge=1024, le=262_144)
    # Trust X-Forwarded-For for client IPs. Enable only behind a reverse proxy you control.
    trust_proxy_headers: bool = Field(default=False)
    # Per-owner chat quota per minute (owners are verified identities, so this is fair behind campus NAT).
    owner_rate_limit_per_minute: int = Field(default=20, ge=1, le=6000)
    # How often each backend process checks for a refreshed index (seconds; 0 disables hot reload).
    index_reload_interval_seconds: int = Field(default=60, ge=0, le=86400)
    # Embeddable website widget: the backend issues anonymous signed sessions to browsers.
    public_widget_enabled: bool = Field(default=True)
    # Optional Sentry error reporting. Leave empty to disable. Free Developer plan is enough for
    # an academic deployment: ~5 000 errors + 10 000 performance events per month.
    sentry_dsn: SecretStr = Field(default=SecretStr(""))
    sentry_traces_sample_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    # Enable the Prometheus /metrics endpoint. Disable if you prefer not to expose it.
    metrics_enabled: bool = Field(default=True)
    # Reuse final answers to repeated standalone questions for this many seconds (0 disables).
    # Each LLM answer costs ~5 000 tokens of the Groq free-tier daily budget.
    answer_cache_ttl_seconds: int = Field(default=21_600, ge=0, le=604_800)
    answer_cache_max_entries: int = Field(default=1000, ge=1, le=100_000)
    # Per-IP ceilings. Generous because a whole campus can share one NAT address.
    session_rate_limit_per_minute: int = Field(default=20, ge=1, le=6000)
    chat_ip_rate_limit_per_minute: int = Field(default=180, ge=1, le=100000)

    @field_validator("app_env")
    @classmethod
    def _valid_env(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in ("development", "production"):
            raise ValueError("APP_ENV must be 'development' or 'production'.")
        return value

    @field_validator("auth_mode")
    @classmethod
    def _valid_auth(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in ("oidc", "guest"):
            raise ValueError("AUTH_MODE must be 'oidc' or 'guest'.")
        return value

    def validate_production(self) -> None:
        """Raise RuntimeError when a production deployment is configured insecurely."""
        if self.app_env != "production":
            return
        problems = []
        if len(self.frontend_signing_secret.get_secret_value()) < 32:
            problems.append("FRONTEND_SIGNING_SECRET must be at least 32 characters.")
        if self.admin_token.get_secret_value() and len(self.admin_token.get_secret_value()) < 32:
            problems.append("ADMIN_TOKEN must be at least 32 characters when set.")
        if any(origin in ("*", "null") for origin in self.cors_origins):
            problems.append("CORS_ORIGINS must list explicit origins, not '*'.")
        if problems:
            raise RuntimeError("Unsafe production configuration: " + " ".join(problems))

    @field_validator("backend_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached validated application settings."""
    return AppSettings()


settings = get_settings()

# =========================================================
# DIRECTORY & FILE PATHS
# =========================================================

DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
HTML_DIR = DATA_DIR / "html"
EXTRACTED_DIR = DATA_DIR / "extracted"
EXCEL_DIR = DATA_DIR / "excel"

PROCESSED_DIR = BASE_DIR / "processed"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
ASSETS_DIR = BASE_DIR / "assets"

FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss_index.bin"
METADATA_PATH = VECTOR_DB_DIR / "metadata.pkl"
FILE_URLS_PATH = PROCESSED_DIR / "file_urls.json"
HTML_PAGES_PATH = PROCESSED_DIR / "html_pages.json"
NAVIGATION_PATH = PROCESSED_DIR / "navigation.json"
EXTRACTED_RAW_PATH = PROCESSED_DIR / "extracted_raw.json"
CHUNKS_PATH = PROCESSED_DIR / "all_chunks.json"
EXTRACT_CACHE_DIR = PROCESSED_DIR / "extract_cache"
OCR_CACHE_DIR = PROCESSED_DIR / "ocr_cache"
OCR_QUEUE_PATH = PROCESSED_DIR / "ocr_queue.json"
VOCABULARY_PATH = PROCESSED_DIR / "vocabulary.json"
PRIVACY_REPORT_PATH = PROCESSED_DIR / "privacy_report.json"
INDEX_INFO_PATH = VECTOR_DB_DIR / "index_info.json"
# "What's new" feed: documents and pages added on the website, written by ingestion/refresh.py.
UPDATES_PATH = PROCESSED_DIR / "updates.json"
REFRESH_LOCK_PATH = PROCESSED_DIR / "refresh.lock"
# Changes the crawler found that are not in the index yet (a later stage failed); retried next time.
PENDING_CHANGES_PATH = PROCESSED_DIR / "pending_changes.json"
# Conversations, messages, feedback and problem reports (SQLite; see backend/store.py).
APP_DB_PATH = BASE_DIR / "storage" / "app.db"


def resolve_device() -> str:
    """Resolve `MODEL_DEVICE=auto` to cuda/cpu without importing torch at config import time."""
    if settings.model_device != "auto":
        return settings.model_device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_hf_model(factory, model_name: str, **kwargs):
    """
    Build a Hugging Face model from its cached snapshot folder, going online only if it is not cached.

    Loading by name checks the Hub for updates, and `local_files_only=True` alone does not stop every
    lookup in sentence-transformers 5.x. With no network (a DNS failure during a restart) the
    knowledge base came up in degraded mode although every model file was on disk. A local path
    never touches the network.
    """
    if not Path(model_name).exists():
        try:
            from huggingface_hub import snapshot_download

            local = snapshot_download(model_name, local_files_only=True)
            return factory(local, **kwargs)
        except Exception:
            pass  # not cached (or incomplete): download below
    return factory(model_name, **kwargs)

# =========================================================
# UI CONSTANTS (Public-safe, no internal model details)
# =========================================================

APP_TITLE = f"{settings.page_icon} {settings.app_title}"
APP_SUBTITLE = settings.app_subtitle
PAGE_ICON = settings.page_icon
LAYOUT = settings.layout
SIDEBAR_STATE = settings.sidebar_state

COLLEGE_NAME = settings.college_name
COLLEGE_WEBSITE = settings.college_website
DEPARTMENT = settings.department

PRIMARY_COLOR = "#800000"
SECONDARY_COLOR = "#D4AF37"
BACKGROUND_COLOR = "#F8F9FA"
TEXT_COLOR = "#222222"
CARD_COLOR = "#FFFFFF"

MAX_HISTORY = settings.max_history_turns
MAX_SOURCES = settings.max_sources
CONFIDENCE_THRESHOLD = settings.confidence_threshold

FOOTER = (
    "Official Information Assistant for National Institute of Technology Kurukshetra"
    " — Verify critical dates & circulars on nitkkr.ac.in"
)

QUICK_QUESTIONS: List[str] = [
    "Academic Calendar",
    "Placement Policy",
    "Hostel Fees",
    "Attendance Policy",
    "Download Academic Calendar",
    "Faculty Information",
    "Admission Process",
    "Library Timings",
]

MENU: List[str] = [
    "💬 AI Assistant",
    "📅 Academic Calendar",
    "📚 Syllabus & Exams",
    "🎓 Admissions & Fees",
    "💼 Placements",
    "🏠 Hostel & Campus",
    "📥 Official Downloads",
    "📍 Website Navigation",
    "🧮 Attendance & CGPA Tools",
    "ℹ About",
]
