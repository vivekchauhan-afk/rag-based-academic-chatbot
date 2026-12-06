"""Pydantic schemas for crawled, extracted, chunked, and retrieved documents."""

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CrawledFileRecord(BaseModel):
    """Metadata record for a downloaded document file."""

    model_config = ConfigDict(str_strip_whitespace=True)

    filename: str = Field(min_length=1)
    url: str = Field(min_length=1)
    type: Literal["pdf", "excel", "html", "other"] = "pdf"
    title: str = ""
    last_modified: str = ""
    etag: str = ""
    parent_url: str = ""
    # SHA-1 of the file's bytes. A re-download with the same hash is not a change, which matters when the
    # server sends no ETag/Last-Modified or the local copy is missing (e.g. on a newly set-up server).
    sha1: str = ""


class HtmlPageRecord(BaseModel):
    """Metadata record for a crawled institutional HTML page."""

    model_config = ConfigDict(str_strip_whitespace=True)

    url: str = Field(min_length=1)
    title: str = ""
    file: str = Field(min_length=1)
    last_modified: str = ""
    etag: str = ""
    content_hash: str = ""


class NavigationItem(BaseModel):
    """Website navigation link discovered during crawling."""

    model_config = ConfigDict(str_strip_whitespace=True)

    parent_title: str = ""
    parent_url: str = ""
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    type: str = "page"


ExtractionMethod = Literal["text", "ocr", "html", "mixed"]


class ExtractedPage(BaseModel):
    """Normalized page record produced during document extraction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    page: Union[int, str] = 1
    url: str = ""
    doc_type: Literal["pdf", "html", "excel"] = "pdf"
    title: str = ""
    category: str = "general"
    doc_date: str = ""  # ISO date (YYYY-MM-DD) or "" when unknown
    year: Optional[int] = None
    extraction: ExtractionMethod = "text"
    quality: float = Field(default=1.0, ge=0.0, le=1.0)


class DocumentChunk(BaseModel):
    """Validated text chunk stored in `all_chunks.json` and `metadata.pkl`."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: int = Field(ge=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    page: Union[int, str] = ""
    url: str = ""
    doc_type: str = "pdf"
    title: str = ""
    category: str = "general"
    doc_date: str = ""
    year: Optional[int] = None
    extraction: str = "text"
    is_table: bool = False
    # Short provenance line prepended to the text for embedding/reranking, e.g.
    # "42nd BoG Minutes | 2017-08-10 | page 12".
    header: str = ""

    @field_validator("url", mode="before")
    @classmethod
    def _coerce_none_url(cls, value: object) -> str:
        return "" if value is None else str(value)

    @property
    def indexed_text(self) -> str:
        """Text that is embedded and reranked: provenance header + body."""
        return f"{self.header}\n{self.text}" if self.header else self.text


class RetrievedChunk(DocumentChunk):
    """Document chunk enriched with reranker or retrieval relevance score."""

    score: float = 0.0
