"""
Deterministic intent router: does the user want a file, a web page, an answer, or a calculation?

Why rules instead of another model call: the decision has to be fast (it runs before retrieval),
explainable (signals are returned and logged), and stable across model versions. Ambiguous wording
falls back to `information`, where the LLM still has the download and navigation tools available.

Intents
-------
download     wants an official file: PDF, form, brochure, circular, date sheet ...
navigate     wants an official web page or portal: website, link, login, "where can I find" ...
information  wants an answer in words (default)
calculator   attendance or CGPA arithmetic with numbers
Mixed requests ("when do exams start? also send the date sheet pdf") set several flags at once.
"""

import re
from dataclasses import dataclass, field
from typing import List, Literal, Tuple

from retrieval.query_analysis import analyze_query, normalize_degrees

IntentName = Literal["download", "navigate", "information", "calculator"]

# (pattern, weight, signal-name). Weights are additive; thresholds below decide the flags.
_DOWNLOAD_RULES: List[Tuple[re.Pattern, float, str]] = [
    (re.compile(r"\bdownload(?:s|ing|able)?\b", re.I), 3.0, "verb:download"),
    (re.compile(r"\bpdfs?\b", re.I), 3.0, "noun:pdf"),
    (re.compile(r"\b(?:brochure|prospectus|handbook|ordinance)s?\b", re.I), 2.0, "noun:publication"),
    (re.compile(r"\b(?:circular|notification|notice|office\s+order)s?\b", re.I), 1.5, "noun:notice"),
    (re.compile(r"\b(?:application|admission|registration|fee|leave|no[-\s]?dues)\s+forms?\b|\bforms?\b|\baffidavits?\b", re.I), 1.5, "noun:form"),
    (re.compile(r"\b(?:date\s*sheet|time\s*table|admit\s+card|result\s+sheet|scheme\s+of\s+studies)\b", re.I), 1.0, "noun:schedule"),
    (re.compile(r"\b(?:file|document|copy|attachment)s?\b", re.I), 1.0, "noun:file"),
    (re.compile(r"\b(?:send|give|share|attach|get)\s+(?:me\s+)?(?:the\s+|a\s+)?", re.I), 0.5, "verb:give"),
    # "send me the academic calendar": a hand-over verb followed (within a few words) by a document name.
    (re.compile(r"\b(?:send|give|share|attach|provide|forward)\s+(?:me\s+|us\s+)?(?:the\s+|a\s+|an\s+)?(?:[\w&.-]+\s+){0,3}?"
                r"(?:calend[ae]r|forms?|brochure|prospectus|handbook|syllabus|date\s*sheet|time\s*table|admit\s+card|"
                r"circular|notice|notification|affidavit|ordinance|merit\s+list|fee\s+structure|scheme)\b", re.I),
     3.0, "phrase:send-document"),
    # Hinglish: "pdf bhejo", "form de do", "calendar chahiye"
    (re.compile(r"\b(?:bhej(?:o|do|na)?|de\s*do|dedo|dena|chahiye|chaiye|milega)\b", re.I), 1.0, "verb:hinglish"),
]

_NAVIGATE_RULES: List[Tuple[re.Pattern, float, str]] = [
    (re.compile(r"\b(?:web\s*site|web\s*page|home\s*page|portal|site)\b", re.I), 2.0, "noun:website"),
    (re.compile(r"\b(?:link|url)s?\b", re.I), 1.5, "noun:link"),
    (re.compile(r"\b(?:log\s*in|login|sign\s*in|erp|lms|moodle)\b", re.I), 2.0, "noun:portal"),
    (re.compile(r"\bpage\b", re.I), 1.5, "noun:page"),
    (re.compile(r"\bwhere\s+(?:can|do|should)\s+i\s+(?:find|see|check|get)\b", re.I), 1.5, "phrase:where-find"),
    (re.compile(r"\b(?:take\s+me\s+to|navigate\s+to|go\s+to|open\s+the)\b", re.I), 3.0, "phrase:take-me"),
    (re.compile(r"\bhow\s+(?:do|can)\s+i\s+(?:reach|access|open|visit)\b", re.I), 2.0, "phrase:how-access"),
]

_QUESTION_RULES: List[Tuple[re.Pattern, float, str]] = [
    (re.compile(r"^\s*(?:what|when|where|who|whom|whose|which|why|how|is|are|can|does|do|did|will|should)\b", re.I), 2.0, "question:wh-start"),
    (re.compile(r"\b(?:what|when|who|which|why|how\s+(?:much|many|long|to))\b", re.I), 1.0, "question:wh"),
    (re.compile(r"\b(?:kya|kab|kitn[aei]|kaun|kaise|kahan|kyun)\b", re.I), 1.5, "question:hinglish"),
    (re.compile(r"\b(?:explain|tell\s+me\s+about|details?\s+(?:of|about|on)|summar(?:y|ize|ise)|describe|eligib\w*|rules?|polic(?:y|ies)|procedure|process|deadline|last\s+date)\b", re.I), 1.5, "question:explain"),
    (re.compile(r"\?\s*$"), 1.0, "question:mark"),
]

_ATTENDANCE_CALC = re.compile(
    r"\b(?:attend\w*|present|classes)\b[^.?!]*?\b\d{1,4}\b[^.?!]*?\b(?:out\s+of|of|/|total)\b[^.?!]*?\b\d{1,4}\b"
    r"|\b\d{1,4}\s*/\s*\d{1,4}\b[^.?!]*\battend",
    re.I,
)
_CGPA_CALC = re.compile(
    r"\b(?:cgpa|sgpa|cpi)\b[^.?!]*\b(?:to|into|in)\s+(?:percentage|percent|%)|\bconvert\b[^.?!]*\b(?:cgpa|sgpa)\b"
    r"|\b(?:cgpa|sgpa)\s*(?:of|is|=)?\s*\d{1,2}(?:\.\d{1,2})?\b[^.?!]*\bpercent",
    re.I,
)

# A short request naming a page ("placement statistics page", "hostel website") wants the page itself.
_PAGE_NOUN = re.compile(r"\b(?:page|web\s*page|web\s*site|site|portal|link)s?\b", re.I)
_SHORT_PAGE_REQUEST_MAX_WORDS = 5

# A "link" or "page" wording that is really about a file ("pdf link", "download page") is a download.
_FILE_LINK = re.compile(r"\b(?:pdf|download|form|brochure|circular)\b[^.?!]{0,20}\b(?:link|url|page)\b|\b(?:link|url)\s+(?:to|for|of)\s+(?:the\s+)?(?:pdf|form|brochure)\b", re.I)

DOWNLOAD_THRESHOLD = 3.0
NAVIGATE_THRESHOLD = 2.5
QUESTION_THRESHOLD = 1.5


@dataclass(frozen=True)
class RoutedIntent:
    primary: IntentName
    wants_download: bool
    wants_navigation: bool
    wants_answer: bool
    wants_latest: bool
    categories: Tuple[str, ...] = ()
    signals: Tuple[str, ...] = field(default_factory=tuple)
    confidence: float = 0.0
    # The part of the message that names the file or page ("send the academic calendar" in a mixed request).
    lookup_query: str = ""

    @property
    def is_lookup_only(self) -> bool:
        """True when the user only wants a file or page, so links can be returned without an essay."""
        return (self.wants_download or self.wants_navigation) and not self.wants_answer

    def status_text(self) -> str:
        if self.primary == "download":
            return "Finding the official document to download..."
        if self.primary == "navigate":
            return "Finding the official page on nitkkr.ac.in..."
        if self.primary == "calculator":
            return "Preparing the calculation..."
        return "Understanding your question..."


def _score(text: str, rules: List[Tuple[re.Pattern, float, str]]) -> Tuple[float, List[str]]:
    total, signals = 0.0, []
    for pattern, weight, name in rules:
        if pattern.search(text):
            total += weight
            signals.append(name)
    return total, signals


# A full stop ends a clause only before whitespace or the end of the text: "B.Tech", "M.Sc" and "Ph.D"
# must stay whole (splitting them sent "Download the B" to the file search).
_CLAUSE_SPLIT = re.compile(r"[?!;\n]+|\.+(?=\s|$)|\b(?:also|plus|aur)\b", re.I)


def _lookup_clause(text: str, rules: List[Tuple[re.Pattern, float, str]]) -> str:
    """In a mixed request, the clause that asks for the file/page; otherwise the whole message."""
    clauses = [c.strip(" ,") for c in _CLAUSE_SPLIT.split(normalize_degrees(text)) if c and c.strip(" ,")]
    if len(clauses) <= 1 or not rules:
        return text
    best = max(clauses, key=lambda c: _score(c, rules)[0])
    return best if _score(best, rules)[0] > 0 else text


def route_intent(question: str) -> RoutedIntent:
    """Classify a (guardrail-checked) user question into download / navigate / information / calculator."""
    text = (question or "").strip()
    query = analyze_query(text)

    if _ATTENDANCE_CALC.search(text) or _CGPA_CALC.search(text):
        return RoutedIntent(
            primary="calculator", wants_download=False, wants_navigation=False, wants_answer=True,
            wants_latest=False, categories=tuple(query.categories), signals=("calc:numbers",), confidence=0.9,
        )

    d_score, d_signals = _score(text, _DOWNLOAD_RULES)
    n_score, n_signals = _score(text, _NAVIGATE_RULES)
    q_score, q_signals = _score(text, _QUESTION_RULES)

    if _FILE_LINK.search(text):
        d_score += 1.5
        n_score = 0.0
        d_signals.append("phrase:file-link")
    elif (_PAGE_NOUN.search(text) and not q_signals
          and len(re.findall(r"[\w&.-]+", text)) <= _SHORT_PAGE_REQUEST_MAX_WORDS):
        n_score += 1.5
        n_signals.append("phrase:short-page-request")

    # The give/share verb only counts when something downloadable is named.
    if d_signals == ["verb:give"] or d_signals == ["verb:hinglish"]:
        d_score = 0.0

    wants_download = d_score >= DOWNLOAD_THRESHOLD
    wants_navigation = n_score >= NAVIGATE_THRESHOLD and not (wants_download and n_score < d_score)
    wants_answer = q_score >= QUESTION_THRESHOLD or not (wants_download or wants_navigation)

    if wants_download and (d_score >= n_score):
        primary: IntentName = "download"
    elif wants_navigation:
        primary = "navigate"
    else:
        primary = "information"

    top = max(d_score, n_score, q_score, 1.0)
    second = sorted([d_score, n_score, q_score])[-2]
    confidence = round(min(1.0, 0.5 + (top - second) / (2 * top)), 2)
    lookup_rules = (_DOWNLOAD_RULES if wants_download else []) + (_NAVIGATE_RULES if wants_navigation else [])
    lookup_query = _lookup_clause(text, lookup_rules) if (wants_download or wants_navigation) else ""

    return RoutedIntent(
        primary=primary,
        wants_download=wants_download,
        wants_navigation=wants_navigation,
        wants_answer=wants_answer,
        wants_latest=query.wants_latest,
        categories=tuple(query.categories),
        signals=tuple(d_signals + n_signals + q_signals),
        confidence=confidence,
        lookup_query=lookup_query,
    )
