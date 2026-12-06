"""PII and secret detection / redaction utilities."""

import re
from typing import Dict, List, Tuple


_SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\b(?:gsk|sk|hf|ghp|gho|github_pat|xoxb|xoxp)[_-][A-Za-z0-9_-]{12,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*\b")),
    ("credential_assignment", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"]?[^\s'\"]{6,}")),
]

_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_CONTEXT_PATTERN = re.compile(
    r"(?i)(?:aadhaar|aadhar|uidai)[^\d]{0,20}(\d{4}[\s-]?\d{4}[\s-]?\d{4})"
)
_AADHAAR_GROUPED_PATTERN = re.compile(r"\b[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}\b")
_CARD_CANDIDATE_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MOBILE_PATTERN = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")

_SENSITIVE_PII_REQUEST_PATTERN = re.compile(
    r"(?i)\b(?:aadhaar|aadhar|pan\s*(?:card|number)|ssn|social\s*security|"
    r"credit\s*card|debit\s*card|cvv|bank\s*account|ifsc|home\s*address|"
    r"personal\s*(?:phone|mobile|email|number|details)|password|api\s*key)\b"
)


def _passes_luhn(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _is_official_nitk_email(email: str) -> bool:
    """Allow public institutional @nitkkr.ac.in contact emails in official answers."""
    domain = email.lower().split("@")[-1]
    return domain == "nitkkr.ac.in" or domain.endswith(".nitkkr.ac.in")


def scan_pii(text: str, allow_official_contacts: bool = False) -> Dict[str, object]:
    """
    Detect sensitive secrets, financial/government PII, and personal contact info.

    Returns a dictionary containing:
        - `sensitive_types`: high-risk identifiers/secrets that must be blocked
        - `contact_types`: personal emails/mobile numbers that should be redacted
        - `all_types`: union of detected PII categories
        - `requests_private_pii`: whether the query asks to extract personal PII
    """
    sensitive_types: List[str] = []
    contact_types: List[str] = []

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            sensitive_types.append(label)

    if _SSN_PATTERN.search(text):
        sensitive_types.append("ssn")

    if _PAN_PATTERN.search(text):
        sensitive_types.append("pan_number")

    if _AADHAAR_CONTEXT_PATTERN.search(text) or _AADHAAR_GROUPED_PATTERN.search(text):
        sensitive_types.append("aadhaar_number")

    for match in _CARD_CANDIDATE_PATTERN.finditer(text):
        digits = re.sub(r"[\s-]", "", match.group(0))
        if _passes_luhn(digits):
            sensitive_types.append("payment_card")
            break

    for match in _EMAIL_PATTERN.finditer(text):
        email = match.group(0)
        if allow_official_contacts and _is_official_nitk_email(email):
            continue
        contact_types.append("email")
        break

    if _MOBILE_PATTERN.search(text):
        # Preserve NITK campus landlines (01744-xxxxxx); flag personal 10-digit mobiles.
        for match in _MOBILE_PATTERN.finditer(text):
            start = max(0, match.start() - 8)
            prefix_ctx = text[start : match.start()]
            if "01744" in prefix_ctx:
                continue
            if not allow_official_contacts:
                contact_types.append("phone_number")
                break

    requests_private_pii = bool(_SENSITIVE_PII_REQUEST_PATTERN.search(text))
    all_types = list(dict.fromkeys(sensitive_types + contact_types))

    return {
        "sensitive_types": list(dict.fromkeys(sensitive_types)),
        "contact_types": list(dict.fromkeys(contact_types)),
        "all_types": all_types,
        "requests_private_pii": requests_private_pii,
    }


def redact_pii(text: str, allow_official_contacts: bool = False) -> Tuple[str, List[str]]:
    """Redact detected PII and secrets from text and return `(cleaned_text, detected_types)`."""
    detected: List[str] = []
    cleaned = text

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(cleaned):
            detected.append(label)
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)

    if _SSN_PATTERN.search(cleaned):
        detected.append("ssn")
        cleaned = _SSN_PATTERN.sub("[REDACTED_SSN]", cleaned)

    if _PAN_PATTERN.search(cleaned):
        detected.append("pan_number")
        cleaned = _PAN_PATTERN.sub("[REDACTED_PAN]", cleaned)

    # Cards first: a 16-digit card in 4-4-4-4 groups also matches the 12-digit Aadhaar grouping,
    # which would mislabel it and leave the last group visible.
    def _replace_card(match: re.Match[str]) -> str:
        digits = re.sub(r"[\s-]", "", match.group(0))
        if _passes_luhn(digits):
            detected.append("payment_card")
            return "[REDACTED_CARD]"
        return match.group(0)

    cleaned = _CARD_CANDIDATE_PATTERN.sub(_replace_card, cleaned)

    if _AADHAAR_CONTEXT_PATTERN.search(cleaned):
        detected.append("aadhaar_number")
        cleaned = _AADHAAR_CONTEXT_PATTERN.sub(
            lambda m: m.group(0).replace(m.group(1), "[REDACTED_AADHAAR]"),
            cleaned,
        )

    if _AADHAAR_GROUPED_PATTERN.search(cleaned):
        detected.append("aadhaar_number")
        cleaned = _AADHAAR_GROUPED_PATTERN.sub("[REDACTED_AADHAAR]", cleaned)

    def _replace_email(match: re.Match[str]) -> str:
        email = match.group(0)
        if allow_official_contacts and _is_official_nitk_email(email):
            return email
        detected.append("email")
        return "[REDACTED_EMAIL]"

    cleaned = _EMAIL_PATTERN.sub(_replace_email, cleaned)

    if not allow_official_contacts and _MOBILE_PATTERN.search(cleaned):
        def _replace_phone(match: re.Match[str]) -> str:
            start = max(0, match.start() - 8)
            if "01744" in cleaned[start : match.start()]:
                return match.group(0)
            detected.append("phone_number")
            return "[REDACTED_PHONE]"

        cleaned = _MOBILE_PATTERN.sub(_replace_phone, cleaned)

    return cleaned, list(dict.fromkeys(detected))
