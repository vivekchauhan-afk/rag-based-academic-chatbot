"""Text-layer quality scoring and garbage filtering for scanned / legacy-font PDFs."""

import re
from collections import Counter
from typing import Iterable, Set

_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_WEIRD_CHARS_RE = re.compile(r"[~{}\^`\\�-]")
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")

# Pages whose real-word ratio is below this, on an image-backed (scanned) page, are re-OCRed.
REOCR_QUALITY_THRESHOLD = 0.80
# Minimum characters for a page to count as having a usable text layer.
MIN_TEXT_CHARS = 40


def build_vocabulary(texts: Iterable[str], min_doc_freq: int = 4) -> Set[str]:
    """Words appearing on at least `min_doc_freq` pages form the corpus vocabulary."""
    df: Counter = Counter()
    for text in texts:
        df.update({w.lower() for w in _WORD_RE.findall(text or "")})
    return {w for w, c in df.items() if c >= min_doc_freq}


def real_word_ratio(text: str, vocabulary: Set[str]) -> float:
    """Share of alphabetic words (len>=3) that belong to the corpus vocabulary."""
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    if len(words) < 8:
        # Too little evidence; Devanagari-only text is fine, otherwise treat as unknown/OK.
        return 1.0
    return sum(1 for w in words if w in vocabulary) / len(words)


def weird_char_ratio(text: str) -> float:
    tokens = (text or "").split()
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if _WEIRD_CHARS_RE.search(t)) / len(tokens)


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def is_garbled_line(line: str, vocabulary: Set[str]) -> bool:
    """A line is garbled when most of its tokens are symbol soup or unknown non-words."""
    stripped = line.strip()
    if not stripped or "|" in stripped:  # keep table rows; they are filtered separately
        return False
    tokens = stripped.split()
    if len(tokens) < 3:
        return bool(_WEIRD_CHARS_RE.search(stripped)) and not any(c.isdigit() for c in stripped)
    if weird_char_ratio(stripped) >= 0.3:
        return True
    words = [w.lower() for w in _WORD_RE.findall(stripped)]
    if len(words) >= 4 and vocabulary:
        known = sum(1 for w in words if w in vocabulary) / len(words)
        return known < 0.35
    return False


def drop_garbled_lines(text: str, vocabulary: Set[str]) -> str:
    """Remove garbled lines (bad OCR layer / legacy Hindi fonts) while keeping good ones."""
    kept = [line for line in (text or "").splitlines() if not is_garbled_line(line, vocabulary)]
    return "\n".join(kept)
