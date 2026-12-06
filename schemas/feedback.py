"""Pydantic schemas for answer feedback, problem reports, conversations and the admin review API."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

FeedbackReason = Literal["", "incorrect", "outdated", "incomplete", "not_relevant", "broken_link", "other"]
ReportCategory = Literal[
    "wrong_answer",
    "outdated_information",
    "broken_link",
    "missing_information",
    "offensive_or_unsafe",
    "other",
]
ReportStatus = Literal["open", "reviewing", "resolved", "dismissed"]


class FeedbackIn(BaseModel):
    """Thumbs up/down on one assistant answer, optionally with a reason and comment."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message_id: int = Field(ge=1)
    rating: Literal["up", "down"]
    reason: FeedbackReason = ""
    comment: str = Field(default="", max_length=1000)


class FeedbackOut(BaseModel):
    message_id: int
    rating: Literal["up", "down"]
    saved: bool = True


class ReportIn(BaseModel):
    """A user report about a specific answer (or a general problem when no message is given)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    message_id: Optional[int] = Field(default=None, ge=1)
    category: ReportCategory
    description: str = Field(min_length=10, max_length=1500)


class ReportOut(BaseModel):
    id: int
    status: ReportStatus = "open"


class ReportStatusIn(BaseModel):
    status: ReportStatus


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class StoredMessage(BaseModel):
    """A persisted chat message. Assistant messages carry the full answer payload (sources, etc.)."""

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    feedback_rating: Optional[Literal["up", "down"]] = None
    feedback_reason: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)


class ReportRecord(BaseModel):
    id: int
    message_id: Optional[int]
    category: str
    description: str
    status: ReportStatus
    created_at: str
    answer_excerpt: Optional[str] = None


class FeedbackSummary(BaseModel):
    total: int
    up: int
    down: int
    down_reasons: Dict[str, int] = Field(default_factory=dict)


ReportList = List[ReportRecord]
