"""Pydantic input/output validation schemas for educational institution tools."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


DocumentCategory = Literal[
    "all",
    "calendar",
    "syllabus",
    "placement",
    "hostel",
    "admission",
    "faculty",
    "exam",
    "fees",
    "library",
]


class SearchDocsInput(BaseModel):
    """Arguments for searching NIT Kurukshetra official academic documents."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=500, description="Search query for official NITK documents.")
    category: DocumentCategory = Field(
        default="all",
        description="Optional academic topic category to refine search.",
    )
    top_k: int = Field(default=6, ge=1, le=12, description="Maximum number of top passages to retrieve.")


class SearchWebInput(BaseModel):
    """Arguments for a live search restricted to the official institute website."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=300, description="What to look up on the official website.")
    max_results: int = Field(default=5, ge=1, le=8)


class FindDownloadsInput(BaseModel):
    """Arguments for finding downloadable official PDFs, notices, forms, or brochures."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=300, description="Document name or topic to search for.")
    max_results: int = Field(default=5, ge=1, le=10)


class NavigateWebsiteInput(BaseModel):
    """Arguments for finding official NIT Kurukshetra website sections and portals."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=300, description="Page, department, or portal to locate.")
    max_results: int = Field(default=3, ge=1, le=8)


class InstitutionalInfoInput(BaseModel):
    """Arguments for quick institutional overview and official campus contacts/links."""

    model_config = ConfigDict(str_strip_whitespace=True)

    topic: Literal[
        "overview",
        "admissions",
        "academics",
        "placements",
        "hostels",
        "library",
        "contact",
    ] = "overview"


class AttendanceCheckInput(BaseModel):
    """Arguments for calculating current attendance percentage and classes needed for threshold."""

    attended_classes: int = Field(ge=0, le=5000, description="Number of classes attended.")
    total_classes: int = Field(ge=1, le=5000, description="Total classes conducted so far.")
    required_percentage: float = Field(
        default=75.0,
        ge=1.0,
        le=100.0,
        description="Minimum required attendance percentage (default 75%).",
    )


class AttendanceCheckOutput(BaseModel):
    """Structured result from attendance eligibility calculator."""

    current_percentage: float
    required_percentage: float
    meets_requirement: bool
    classes_needed_to_reach_target: int
    classes_can_miss_safely: int
    note: str


class CgpaConvertInput(BaseModel):
    """Arguments for converting NIT Kurukshetra CGPA (10-point scale) or checking division."""

    cgpa: float = Field(ge=0.0, le=10.0, description="CGPA on a 10.0 scale.")
    conversion_factor: Optional[float] = Field(
        default=None,
        ge=8.0,
        le=11.0,
        description="Optional institute conversion multiplier if specified in student handbook.",
    )


class CgpaConvertOutput(BaseModel):
    """Structured CGPA summary output."""

    cgpa: float
    approximate_percentage: Optional[float]
    formula_used: str
    note: str
