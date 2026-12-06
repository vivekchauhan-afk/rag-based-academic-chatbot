"""Infer human-readable title, category, and date for institutional documents."""

import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Optional, Tuple

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
            ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
            ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ],
        start=1,
    )
    for m in names
}

# Ordered: first match wins. Patterns run against a lowercased "filename + title" haystack.
_CATEGORY_RULES = [
    ("bog_minutes", r"\b(?:bog|board\s+of\s+governors?)\b.*\b(?:minutes|mintues|minuites)\b|\bminutes\b.*\bbog\b|\bminutes[-\s]of[-\s]\d+"),
    ("bog_agenda", r"\b(?:bog|board\s+of\s+governors?)\b.*\bagenda\b|\bagenda\b.*\bbog\b|agenda[-\s]papers"),
    ("senate", r"\bsenate\b"),
    ("calendar", r"\bacad(?:emic)?[-\s]*cal(?:endar|ender)?\b|\bcalendar\b|\bholidays?\b"),
    ("syllabus", r"\bsyllabus\b|\bcurriculum\b|\bscheme\b|\bcourse\s+structure\b"),
    ("exam", r"\bdate\s*sheet\b|\bdatesheet\b|\bexam(?:ination)?s?\b|\bresult\b"),
    ("placement", r"\bplacement\b|\btnp\b|\bt\s*&\s*p\b|\brecruit"),
    ("admission", r"\badmission\b|\bjosaa\b|\bcsab\b|\bccmt\b|\bprospectus\b|\beligibility\b"),
    ("fees", r"\bfees?\b|\btuition\b|\brefund\b"),
    ("hostel", r"\bhostel\b|\bmess\b|\bwarden\b"),
    ("faculty", r"\bfaculty\b|\bstaff\b|\brecruitment\b|\bprofessor\b"),
    ("scholarship", r"\bscholarship\b|\bstipend\b|\bfellowship\b"),
    ("library", r"\blibrary\b"),
    ("finance", r"\bannual\s+(?:report|accounts?)\b|\bbudget\b|\baudit\b|\bfinance\b"),
    ("notice", r"\bnotice\b|\bcircular\b|\bnotification\b|\boffice\s+order\b"),
]
_CATEGORY_RES = [(name, re.compile(pattern)) for name, pattern in _CATEGORY_RULES]

_ORDINAL_RE = re.compile(r"\b(\d{1,3})\s*(?:st|nd|rd|th)\b", re.IGNORECASE)


def _valid(y: int, m: int, d: int) -> Optional[date]:
    if not (1990 <= y <= 2035):
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _two_digit_year(yy: int) -> int:
    return 2000 + yy if yy < 50 else 1900 + yy


def find_date(text: str) -> Optional[date]:
    """Find the first plausible calendar date in free text or a filename."""
    if not text:
        return None
    s = text.replace("_", " ")

    # dd.mm.yyyy / dd-mm-yyyy / dd/mm/yyyy
    for m in re.finditer(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?!\d)", s):
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        yr = int(y) if len(y) == 4 else _two_digit_year(int(y))
        found = _valid(yr, mo, d)
        if found:
            return found

    # 1st March, 2019 / 1 March 2019 / March 1, 2019
    for m in re.finditer(
        r"(?i)\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3,9})[,.]?\s+(\d{4})\b", s
    ):
        mo = _MONTHS.get(m.group(2).lower())
        if mo:
            found = _valid(int(m.group(3)), mo, int(m.group(1)))
            if found:
                return found
    for m in re.finditer(r"(?i)\b([a-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", s):
        mo = _MONTHS.get(m.group(1).lower())
        if mo:
            found = _valid(int(m.group(3)), mo, int(m.group(2)))
            if found:
                return found

    # ddmmyyyy glued (e.g. 11082020, 21102021) — only in filenames/compact tokens
    for m in re.finditer(r"(?<!\d)(\d{2})(\d{2})(20\d{2})(?!\d)", s):
        found = _valid(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if found:
            return found
    return None


def find_year(text: str) -> Optional[int]:
    """Find a year or academic session (2024-25 -> 2024) in text."""
    if not text:
        return None
    m = re.search(r"(?<!\d)(20\d{2}|19[89]\d)\s*[-–/]\s*(\d{2}|\d{4})(?!\d)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"(?<!\d)(20[0-3]\d|19[89]\d)(?!\d)", text)
    return int(m.group(1)) if m else None


def http_date_to_iso(value: str) -> str:
    """Convert an HTTP Last-Modified header to an ISO date string."""
    if not value:
        return ""
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return ""


def humanize_filename(filename: str) -> str:
    """Turn `42nd-BoG-minutes.1509686172.pdf` into `42nd BoG minutes`."""
    stem = re.sub(r"\.(pdf|txt|html?|xlsx?)$", "", filename, flags=re.IGNORECASE)
    stem = re.sub(r"\.\d{8,}$", "", stem)  # WordPress upload timestamps
    stem = re.sub(r"[-_]+", " ", stem)
    stem = re.sub(r"\b(?:ilovepdf|compressed|min|final|f)\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    return stem or filename


def classify(filename: str, title: str = "", first_text: str = "") -> str:
    """Assign a coarse document category used for filtering and query routing."""
    haystack = f"{filename} {title}".lower().replace("-", " ").replace("_", " ")
    for name, pattern in _CATEGORY_RES:
        if pattern.search(haystack):
            return name
    lead = (first_text or "")[:600].lower()
    for name, pattern in _CATEGORY_RES:
        if pattern.search(lead):
            return name
    return "general"


def infer_metadata(
    filename: str,
    title: str = "",
    first_text: str = "",
    last_modified: str = "",
) -> Tuple[str, str, str, Optional[int]]:
    """
    Return `(title, category, doc_date_iso, year)`.

    Date priority: explicit date in filename/title -> date in the first page text ->
    year/session in filename/title -> HTTP Last-Modified header.
    """
    clean_title = re.sub(r"\s+", " ", title).strip()
    if len(clean_title) > 100:
        # Some page <title>s are whole sentences; keep the leading segment.
        clean_title = re.split(r"\s+[–|-]\s+|[.:;]", clean_title)[0].strip()[:100]
    clean_title = clean_title or humanize_filename(filename)
    category = classify(filename, clean_title, first_text)

    found = find_date(f"{filename} {clean_title}") or find_date((first_text or "")[:1500])
    if found:
        return clean_title, category, found.isoformat(), found.year

    year = find_year(f"{filename} {clean_title}") or find_year((first_text or "")[:800])
    if year:
        return clean_title, category, "", year

    if last_modified:
        iso = last_modified if re.match(r"^\d{4}-\d{2}-\d{2}$", last_modified) else http_date_to_iso(last_modified)
        if iso:
            return clean_title, category, iso, int(iso[:4])
    return clean_title, category, "", None


def meeting_number(text: str) -> Optional[int]:
    """Extract the meeting ordinal from names like '42nd BoG Minutes'."""
    m = _ORDINAL_RE.search(text or "")
    return int(m.group(1)) if m else None


def today_iso() -> str:
    return datetime.now().date().isoformat()
