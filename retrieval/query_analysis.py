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
# Questions about the meeting records themselves ("what did the BoG approve on ...", "senate minutes").
_ABOUT_MEETINGS_RE = re.compile(
    r"(?i)\b(?:bog|board\s+of\s+governors?|senate|minutes|agenda|meetings?|resolutions?|resolved|"
    r"approved\s+by|ratif(?:y|ied|ication))\b"
)


# Degree names are written many ways ("B.Tech", "B. Tech", "BTech", and "B.Teh" in one official file
# name). Split on punctuation they become "b" + "tech", and "tech" then matches "Technology" in every
# title, so a B.Tech request returned MBA fee structures. Fold each spelling to one token first.
_DEGREE_RES = [
    (re.compile(r"(?i)(?<![a-z0-9])([bm])\s*\.?\s*te(?:c)?h(?![a-z0-9])\.?"), r"\1tech"),
    (re.compile(r"(?i)(?<![a-z0-9])b\s*\.?\s*arch(?![a-z0-9])\.?"), "barch"),
    (re.compile(r"(?i)(?<![a-z0-9])([bm])\s*\.?\s*sc(?![a-z0-9])\.?"), r"\1sc"),
    (re.compile(r"(?i)(?<![a-z0-9])ph\s*\.?\s*d(?![a-z0-9])\.?"), "phd"),
    (re.compile(r"(?i)(?<![a-z0-9])m\s*\.?\s*b\s*\.?\s*a(?![a-z0-9])\.?"), "mba"),
    (re.compile(r"(?i)(?<![a-z0-9])m\s*\.?\s*c\s*\.?\s*a(?![a-z0-9])\.?"), "mca"),
]


def normalize_degrees(text: str) -> str:
    for rx, repl in _DEGREE_RES:
        text = rx.sub(repl, text or "")
    return text


_INSTITUTE_RE = re.compile(
    r"(?i)(?:\b(?:at|of|in|for)\s+)?(?:\bthe\s+)?(?:\bnit\s*-?\s*(?:kurukshetra|kkr)\b|\bnitkkr\b|"
    r"\bnational\s+institute\s+of\s+technology,?\s*(?:\(\s*nit\s*\)\s*)?kurukshetra\b)"
)


def strip_institute_name(question: str) -> str:
    """
    Drop "at NIT Kurukshetra" (and variants) from a search query.

    Every indexed document is about the institute, so the name adds no information, but it
    dominates short query embeddings and pulls generic "National Institute of Technology,
    Kurukshetra" pages above the passage that answers the question (measured: the grade-point
    table fell out of the top 5 000 dense hits with the name, and ranked first without it).
    """
    stripped = " ".join(_INSTITUTE_RE.sub(" ", question or "").split()).strip(" ,?")
    return stripped if len(stripped.split()) >= 2 else (question or "")


@dataclass
class QueryIntent:
    years: List[int] = field(default_factory=list)
    wants_latest: bool = False
    categories: List[str] = field(default_factory=list)
    meeting_number: Optional[int] = None
    # True when the user asks about BoG/Senate proceedings rather than a rule or fact.
    about_meetings: bool = False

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
        about_meetings=bool(meeting) or bool(_ABOUT_MEETINGS_RE.search(q)),
    )
