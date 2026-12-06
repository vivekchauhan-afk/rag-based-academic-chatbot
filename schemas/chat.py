"""Pydantic schemas for FastAPI chat endpoints, guardrails, and UI responses."""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatTurn(BaseModel):
    """Single conversational turn passed in chat history."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """Validated incoming user chat payload."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1500)
    history: List[ChatTurn] = Field(default_factory=list, max_length=20)
    session_id: Optional[str] = Field(default=None, max_length=128)
    # Existing conversation to append to; omitted or unknown ids start a new conversation.
    conversation_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace.")
        return cleaned


class SourceItem(BaseModel):
    """Citation metadata for a supporting retrieved document chunk or live web page."""

    source: str = Field(min_length=1)
    page: Union[int, str] = ""
    score: float = 0.0
    url: str = ""
    snippet: str = ""
    title: str = ""
    doc_date: str = ""
    origin: Literal["document", "web"] = "document"
    citation: Optional[int] = Field(default=None, ge=1, description="Number used as [n] in the answer.")


def _require_http_url(value: str) -> str:
    """Links shown as buttons must be absolute http(s) URLs (no javascript:, data:, relative paths)."""
    cleaned = (value or "").strip()
    if not cleaned.lower().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    return cleaned


class DownloadItem(BaseModel):
    """Ranked downloadable official document result."""

    filename: str = Field(min_length=1)
    url: str = Field(min_length=1, max_length=2048)
    title: str = ""
    score: float = 0.0

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _require_http_url(value)


class NavigationResult(BaseModel):
    """Ranked website page navigation result."""

    parent_title: str = ""
    parent_url: str = ""
    title: str = Field(min_length=1)
    url: str = Field(min_length=1, max_length=2048)
    score: float = 0.0

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        return _require_http_url(value)


class ToolExecutionTrace(BaseModel):
    """Sanitized record of an educational tool invoked for a query."""

    tool_name: str = Field(min_length=1)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result_count: int = Field(default=0, ge=0)
    status: Literal["ok", "empty", "error"] = "ok"


GuardrailCategory = Literal[
    "safe",
    "prompt_injection",
    "architecture_probe",
    "pii_detected",
    "off_topic",
    "unsafe_content",
    "output_leakage",
    "invalid_input",
]


class GuardrailDecision(BaseModel):
    """Outcome of input, context, or output guardrail verification."""

    allowed: bool
    stage: Literal["input", "context", "output"]
    category: GuardrailCategory = "safe"
    blocked_reason: Optional[str] = None
    redacted_text: str = ""
    pii_detected: List[str] = Field(default_factory=list)
    injection_detected: bool = False
    architecture_probe: bool = False
    off_topic: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    """Validated response payload returned by FastAPI to Streamlit or API clients."""

    answer: str = Field(min_length=1)
    sources: List[SourceItem] = Field(default_factory=list)
    downloads: List[DownloadItem] = Field(default_factory=list)
    navigation: List[NavigationResult] = Field(default_factory=list)
    tools_used: List[ToolExecutionTrace] = Field(default_factory=list)
    guardrail_status: GuardrailCategory = "safe"
    blocked: bool = False
    pii_redacted: bool = False
    confidence: float = 0.0
    latency_ms: float = Field(default=0.0, ge=0.0)
    # Set by the API once the exchange is persisted; the UI uses message_id for feedback/reports.
    conversation_id: Optional[str] = None
    message_id: Optional[int] = None
    # What the assistant understood: download | navigate | information | calculator | greeting.
    intent: Optional[str] = None


class HealthResponse(BaseModel):
    """Public-safe service readiness payload (never exposes internal model/stack names)."""

    status: Literal["ok", "degraded"]
    institute: str
    knowledge_base_ready: bool
    indexed_chunks: int = Field(ge=0)
    downloadable_files: int = Field(ge=0)
    navigation_pages: int = Field(ge=0)
    # When the document index was last rebuilt (ISO time, public-safe).
    last_updated: str = ""


class QuickQuestionsResponse(BaseModel):
    """Suggested prompts and public campus links for the UI."""

    college_name: str
    college_website: str
    quick_questions: List[str]
    topics: List[str]
