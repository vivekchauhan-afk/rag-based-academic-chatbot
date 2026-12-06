"""Lightweight query understanding: years, freshness intent, topic category, meeting numbers."""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional

_FRESHNESS_RE = re.compile(
    r"(?i)\b(?:latest|current(?:ly)?|recent(?:ly)?|new(?:est)?|upcoming|this\s+(?:year|semester|session|month)|"
    r"next\s+(?:semester|session|year)|now|today|present|abhi|naya|nayi)\b"
)

_CATEGORY_HINTS = [
    ("bog_minutes", r"\b(?:bog|board\s+of\s+governors?)\b.*\bminutes\b|\bminutes\b.*\b(?:bog|board)\b"),
    ("bog_agenda", r"\b(?:bog|board\s+of\s+governors?)\b"),
    ("senate", r"\bsenate\b"),
    ("calendar", r"\bcalendar\b|\bholidays?\b|\bvacation\b|\bsemester\s+(?:start|begin|end)s?\b"),
    ("syllabus", r"\bsyllabus\b|\bcurriculum\b|\bcourse\s+(?:structure|scheme)\b"),
    ("exam", r"\bexam(?:ination)?s?\b|\bdate\s*sheet\b|\bmid[-\s]?sem\b|\bend[-\s]?sem\b"),
    ("placement", r"\bplacements?\b|\bpackage\b|\brecruiters?\b|\bctc\b|\bt\s*&\s*p\b|\btnp\b"),
    ("admission", r"\badmissions?\b|\bjosaa\b|\bcsab\b|\bccmt\b|\beligibility\b|\bcut[-\s]?off\b"),
    ("fees", r"\bfees?\b|\btuition\b|\brefund\b"),
    ("hostel", r"\bhostels?\b|\bmess\b|\bwarden\b"),
    ("faculty", r"\bfaculty\b|\bprofessors?\b|\bhod\b|\bhead\s+of\s+(?:the\s+)?department\b"),
    ("scholarship", r"\bscholarships?\b|\bstipend\b|\bfellowship\b"),
    ("library", r"\blibrary\b"),
]
_CATEGORY_RES = [(name, re.compile(p, re.IGNORECASE)) for name, p in _CATEGORY_HINTS]

_YEAR_RE = re.compile(r"(?<!\d)(20[0-3]\d|19[89]\d)(?:\s*[-–/]\s*(\d{2}|\d{4}))?(?!\d)")
_MEETING_RE = re.compile(r"(?i)\b(\d{1,3})\s*(?:st|nd|rd|th)\s+(?:bog|board|senate|meeting)\b")


@dataclass
class QueryIntent:
    years: List[int] = field(default_factory=list)
    wants_latest: bool = False
    categories: List[str] = field(default_factory=list)
    meeting_number: Optional[int] = None

    @property
    def primary_category(self) -> Optional[str]:
        return self.categories[0] if self.categories else None


def analyze_query(question: str) -> QueryIntent:
    q = question or ""
    years: List[int] = []
    for m in _YEAR_RE.finditer(q):
        years.append(int(m.group(1)))
    current_year = date.today().year
    # Explicit years like "2025" are not "latest" intent by themselves unless they are current.
    wants_latest = bool(_FRESHNESS_RE.search(q)) and not any(y < current_year - 1 for y in years)
    categories = [name for name, rx in _CATEGORY_RES if rx.search(q)]
    meeting = _MEETING_RE.search(q)
    return QueryIntent(
        years=sorted(set(years)),
        wants_latest=wants_latest,
        categories=categories,
        meeting_number=int(meeting.group(1)) if meeting else None,
    )
