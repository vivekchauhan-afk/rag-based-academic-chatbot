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


def content_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokens without stopwords (keeps decimals like 7.5)."""
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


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
            items.append({"question": q, "gold": gold, "set": path.name, "topic": row.get("topic", "")})
    return items[:limit] if limit else items
