"""Shared helpers for loading gold QA sets and scoring answer evidence."""

import json
import re
from pathlib import Path
from typing import Dict, List

from config import BASE_DIR, PROCESSED_DIR

EVAL_DIR = PROCESSED_DIR / "eval"

GOLD_FILES = [
    BASE_DIR / "data" / "evaluation_dataset.json",
    PROCESSED_DIR / "qa_pairs_gold.json",
]

_UNANSWERABLE_RE = re.compile(
    r"(?i)\b(?:not\s+(?:specified|mentioned|provided|available|stated|given|clear|explicitly)|"
    r"no\s+(?:information|mention|details?)|does\s+not\s+(?:specify|mention|provide|state))\b"
)

_STOPWORDS = set(
    """a an the and or of to in on at for from by with as is are was were be been being this that these
    those it its it's into over under about above below than then there their they them he she his her
    we our you your i me my can could should would may might will shall do does did done has have had
    not no yes also such which who whom whose what when where why how all any each other some more most
    per via within without upon only same so very just one two three four five first second third
    provided text document according mentioned stated given following include includes including""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


_STOPWORDS |= set(
    # Weekday names (documents print "(Friday)" inconsistently) and Hinglish function words.
    """monday tuesday wednesday thursday friday saturday sunday
    hai hain ka ki ke ko me mein se tak liye kya kitna kitni kitne kaise kab aur ya bhi ise isko par kar karna sakte sakta sakti chahiye dena dene lena""".split()
)

_DIGIT_GROUP_RE = re.compile(r"(?<=\d),(?=\d)")
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")
_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
                "october", "november", "december"]


def _spell_date(m: "re.Match[str]") -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
    return f"{day} {_MONTH_NAMES[month - 1]} {year}" if 1 <= month <= 12 and 1 <= day <= 31 else m.group(0)


def content_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokens without stopwords (keeps decimals like 7.5).

    Normalised so equal facts match however they are printed: digit-group commas are removed
    ("62,500" / Indian "1,13,900" -> "62500" / "113900"), numeric dates are spelled out
    ("11-12-2026" -> "11 december 2026") and leading zeros dropped ("09" -> "9").
    """
    text = _DIGIT_GROUP_RE.sub("", (text or "").lower())
    text = _NUMERIC_DATE_RE.sub(_spell_date, text)
    tokens = (t.lstrip("0") or "0" if t.isdigit() else t for t in _TOKEN_RE.findall(text))
    return [t for t in tokens if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


def answer_key_terms(question: str, gold: str) -> List[str]:
    """Terms that carry the answer: gold-answer content tokens that are not already in the question."""
    q_terms = set(content_tokens(question))
    gold_terms = list(dict.fromkeys(content_tokens(gold)))
    novel = [t for t in gold_terms if t not in q_terms]
    return novel if len(novel) >= 2 else gold_terms


def evidence_coverage(key_terms: List[str], passage: str) -> float:
    """Fraction of answer key terms present in a passage."""
    if not key_terms:
        return 0.0
    tokens = set(content_tokens(passage))
    return sum(1 for t in key_terms if t in tokens) / len(key_terms)


CURATED_GOLD = Path(__file__).resolve().parent / "gold_curated.json"

# The auto-generated gold sets were written by an LLM from raw chunks. A large share are not questions a
# student would ask: they refer to "Document 1" or "the text", ask what "occurs on PC according to the
# academic calendar" (timetable-grid artefacts), or quiz textbook syllabus content. Measured on a random
# sample of 40, roughly 40-50% were such noise, so results are reported for the clean subset as well.
_NOISY_QUESTION_RE = re.compile(
    r"(?i)\bdocument\s*\d\b|\bthe\s+(?:given\s+)?(?:text|context|passage)\b|\bin\s+this\s+context\b|"
    r"\bacademic\s+context\b|\breferred\s+to\s+as\b|\bassociated\s+with\b.*\b(?:PC|PE|OE|ELR|EPR)\b|"
    r"\bacademic\s+calendar\b.*\b(?:marks|denote|course|subject|credits?|day|steps|organi[sz]ed|determine|events)\b|"
    r"\b(?:marks|denote|course|subject|credits?|steps|events)\b.*\bacademic\s+calendar\b|"
    r"\b(?:in\s+what|which)\s+subject\s+does\b|\bhow\s+does\s+.{0,40}\boccur\b|\bthe\s+\d+\s+in\s+relation\b|"
    r"\boccur(?:s|rence|rences)?\b.*\bacademic\s+calendar\b|\baccording\s+to\s+the\s+academic\s+calendar\b|"
    r"\b(?:steps|how)\s+to\s+(?:find|locate)\b.*\bcalendar\b|\bon\s+the\s+\w*\d\w*\s+academic\s+calendar\b|"
    r"'[^']{0,4}'|\bwhat\s+(?:are|is)\s+(?:run-of-river|tidal|storage)\b|\becological\s+pyramids?\b|\bplane\s+trusses\b"
)


def is_noisy_question(question: str) -> bool:
    """Heuristic flag for auto-generated questions that no student would ask (see above)."""
    return bool(_NOISY_QUESTION_RE.search(question or ""))


def load_gold(limit: int | None = None, paths: List[Path] | None = None) -> List[Dict[str, str]]:
    """Load answerable gold QA pairs (deduplicated by question).

    `paths` defaults to the auto-generated sets in GOLD_FILES; pass `[CURATED_GOLD]` for the
    hand-checked set of real student questions.
    """
    items: List[Dict[str, str]] = []
    seen = set()
    for path in paths or GOLD_FILES:
        if not path.exists():
            continue
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in data:
            q = (row.get("question") or "").strip()
            gold = (row.get("gold_answer") or row.get("answer") or "").strip()
            if not q or not gold or q.lower() in seen:
                continue
            if _UNANSWERABLE_RE.search(gold):
                continue
            if len(content_tokens(gold)) < 2:
                continue
            seen.add(q.lower())
            items.append({
                "question": q,
                "gold": gold,
                "set": path.name,
                "topic": row.get("topic", ""),
                # Official document the gold answer was checked against (curated set only).
                "url": row.get("url", ""),
            })
    return items[:limit] if limit else items


def same_document(url_a: str, url_b: str) -> bool:
    """True when two URLs name the same official file (scheme, case and trailing slash ignored)."""
    def norm(u: str) -> str:
        u = (u or "").strip().lower().split("#")[0].split("?")[0].rstrip("/")
        return u.replace("https://", "").replace("http://", "").replace("www.", "")
    return bool(url_a and url_b) and norm(url_a) == norm(url_b)
