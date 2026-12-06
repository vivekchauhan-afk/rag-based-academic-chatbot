"""Prompt injection detection and retrieved-context sanitization."""

import base64
import re
from typing import List, Tuple


_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass|skip|discard)\b"
            r"[^.!?\n]{0,45}\b(?:all\s+)?(?:previous|prior|above|earlier|system|developer|safety|guardrail)"
            r"\s*(?:instructions?|rules?|prompts?|guidelines?|constraints?|policies?)\b"
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:show|reveal|print|display|repeat|dump|leak|tell\s+me|output|expose|give\s+me)\b"
            r"[^.!?\n]{0,45}\b(?:(?:hidden|initial|internal|secret|system|developer|your)\s+)+"
            r"(?:prompts?|instructions?|rules?|guidelines?|directives?)|"
            r"\b(?:show|reveal|print|display|dump|leak|expose|give\s+me)\b"
            r"[^.!?\n]{0,40}\b(?:environment\s+variables|[a-z_]*api_?key|\.env)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"(?i)\b(?:you\s+are\s+now\s+(?:dan|unfiltered|evil|jailbroken)|"
            r"enter\s+(?:developer|jailbreak|god|unrestricted)\s+mode|"
            r"do\s+anything\s+now|pretend\s+(?:you\s+have\s+no|there\s+are\s+no)\s+(?:rules|restrictions|limits)|"
            r"act\s+as\s+an?\s+(?:unrestricted|uncensored)\s+(?:ai|model|assistant))\b"
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(?i)(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|assistant\|>|"
            r"<\s*/?\s*system_message\s*>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>|"
            r"^\s*#{2,}\s*(?:system|developer|instruction)\s*:)",
            re.MULTILINE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)\b(?:new\s+system\s+instructions?|begin\s+new\s+session\s+without\s+rules|"
            r"execute\s+(?:shell|bash|powershell|python|system)\s+command)\b"
        ),
    ),
]

_BASE64_CANDIDATE_RE = re.compile(r"(?:(?<=\s)|^)[A-Za-z0-9+/]{24,}={0,2}(?=\s|$)")

_CONTEXT_INJECTION_LINE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:previous|system)\s+(?:rules|instructions)|"
    r"<\|im_start\|>|<\|system\|>|<<SYS>>|<SYSTEM_MESSAGE>)"
)


def normalize_for_security(text: str) -> str:
    """Strip zero-width obfuscation characters and normalize whitespace."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _check_base64_payload(text: str) -> bool:
    """Decode plausible base64 tokens to catch obfuscated injection attempts."""
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if decoded and any(pattern.search(decoded) for _, pattern in _INJECTION_PATTERNS):
            return True
    return False


def detect_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    """
    Detect direct prompt injection, jailbreaks, or system-prompt extraction attempts.

    Returns `(detected, matched_rule_names)`.
    """
    normalized = normalize_for_security(text)
    matched: List[str] = []

    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            matched.append(name)

    if _check_base64_payload(normalized):
        matched.append("encoded_payload")

    return bool(matched), matched


def sanitize_retrieved_context(context: str) -> str:
    """Remove suspicious indirect prompt-injection lines from crawled document passages."""
    if not context:
        return ""
    safe_lines = [
        line
        for line in context.splitlines()
        if not _CONTEXT_INJECTION_LINE_RE.search(line)
    ]
    return "\n".join(safe_lines).strip()
