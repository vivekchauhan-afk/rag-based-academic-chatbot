"""
Remove student-level personal records (roll numbers + names + grades) at ingestion time.

BoG/Senate papers contain result lists, degree-award lists and fee-defaulter lists with
roll numbers, student and parent names and CGPAs. Those must never reach the index: a
chatbot cannot reliably refuse to reveal data it can retrieve.
"""

import re
from typing import Dict, List, Tuple

PRIVACY_NOTE = "[Student-level personal records omitted for privacy.]"

_HEADER_ID_RE = re.compile(r"(?i)\b(?:roll\s*(?:no|number|#)|enrol+ment|regn\.?\s*no|registration\s*no|reg\.?\s*no)\b")
_HEADER_PERSON_RE = re.compile(
    r"(?i)\b(?:student'?s?\s*name|name\s+of\s+(?:the\s+)?(?:student|candidate|scholar)|"
    r"father'?s?\s*name|mother'?s?\s*name|f/?o\s*name|guardian)\b"
)
_HEADER_GRADE_RE = re.compile(r"(?i)\b(?:cgpa|sgpa|o?gpa|marks|grade|percentage|division|d\.?o\.?b|date\s+of\s+birth)\b")

# Institute roll numbers: 6-9 digits (e.g. 109169, 1140877, 6120018, 12112034).
_ROLL_RE = re.compile(r"(?<![\d.,/-])\d{6,9}(?![\d.,/-])")
_CGPA_RE = re.compile(r"(?<![\d.])(?:[4-9]|10)\.\d{2,4}(?![\d.])")
_NAME_WORD_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_AMOUNT_RE = re.compile(r"(?<![\w.])\d[\d,]*(?![\w.])")
_FEE_ROW_RE = re.compile(
    r"(?i)\b(?:fees?|tuition|seater|seat\s+rent|charges|total|room|mess|deposit|advance|security|fund)\b"
)
_CONTACT_RE = re.compile(r"@|\b(?:phone|mobile|tel|fax|e-?mail)\b|\b[6-9]\d{9}\b", re.IGNORECASE)
_NON_NAME_WORDS = {
    "Professor", "Associate", "Assistant", "Rs", "Lacs", "Lakh", "Lakhs", "Department", "Engineering",
    "Total", "Grand", "Annexure", "Item", "Pay", "Level", "Scale", "Basic", "Amount", "Board", "Institute",
    "Technology", "National", "Kurukshetra", "Haryana", "Computer", "Civil", "Electrical", "Mechanical",
    "Electronics", "Production", "Industrial", "Mathematics", "Physics", "Chemistry", "Humanities",
}


def is_student_table_header(header_line: str) -> bool:
    has_id = bool(_HEADER_ID_RE.search(header_line))
    has_person = bool(_HEADER_PERSON_RE.search(header_line))
    has_grade = bool(_HEADER_GRADE_RE.search(header_line))
    return (has_id and (has_person or has_grade)) or (has_person and has_grade)


def is_student_record_line(line: str) -> bool:
    """A single row/line that pairs a roll number with a personal name and/or a CGPA."""
    if not _ROLL_RE.search(line):
        return False
    names = [w for w in _NAME_WORD_RE.findall(line) if w not in _NON_NAME_WORDS]
    has_cgpa = bool(_CGPA_RE.search(line))
    if has_cgpa:
        return len(names) >= 1
    # A fee row ("| Tuition Fee (per sem) | 62500 | ... | 500000 |") has a 6-digit total that looks
    # like a roll number. Exempt rows that name a fee item and carry several amounts, but never rows
    # with contact details.
    if _FEE_ROW_RE.search(line) and len(_AMOUNT_RE.findall(line)) >= 4 and not _CONTACT_RE.search(line):
        return False
    return len(names) >= 2 and len(line.split()) <= 30


def _split_markdown_tables(text: str) -> List[Tuple[bool, List[str]]]:
    """Group lines into (is_table_block, lines) segments."""
    segments: List[Tuple[bool, List[str]]] = []
    for line in text.splitlines():
        is_row = line.lstrip().startswith("|")
        if segments and segments[-1][0] == is_row:
            segments[-1][1].append(line)
        else:
            segments.append((is_row, [line]))
    return segments


def scrub_student_records(text: str) -> Tuple[str, Dict[str, int]]:
    """
    Remove student-record tables and rows.

    * Markdown tables whose header looks like a student list are replaced by a short note.
    * After a student-list header line in plain text (OCR output), id-bearing lines are dropped.
    * Any remaining line that pairs a roll number with names/CGPA is dropped.
    """
    stats = {"tables_removed": 0, "lines_removed": 0}
    out: List[str] = []

    for is_table, lines in _split_markdown_tables(text or ""):
        if is_table:
            header = lines[0]
            if is_student_table_header(header) or (
                len(lines) >= 4 and sum(is_student_record_line(l) for l in lines[1:]) / (len(lines) - 1) >= 0.5
            ):
                stats["tables_removed"] += 1
                out.append(PRIVACY_NOTE)
                continue
            kept = [lines[0]] + [l for l in lines[1:] if not is_student_record_line(l)]
            stats["lines_removed"] += len(lines) - len(kept)
            out.extend(kept)
            continue

        in_student_list = False
        for line in lines:
            if is_student_table_header(line):
                in_student_list = True
                stats["lines_removed"] += 1
                continue
            if in_student_list and _ROLL_RE.search(line):
                stats["lines_removed"] += 1
                continue
            if is_student_record_line(line):
                stats["lines_removed"] += 1
                continue
            out.append(line)

    cleaned = "\n".join(out)
    if stats["lines_removed"] >= 5 and PRIVACY_NOTE not in cleaned:
        cleaned = f"{cleaned}\n{PRIVACY_NOTE}".strip()
    return cleaned, stats
