"""Domain, architecture-protection, safety, and output-leakage guardrail policies."""

import re
from typing import List, Optional, Tuple

from guardrails.pii import redact_pii
from schemas.chat import ChatTurn


_GREETING_OR_META_RE = re.compile(
    r"^(?:hi+|hello+|hey+|helo+|namaste|good\s+(?:morning|afternoon|evening)|"
    r"thanks?|thank\s+you|who\s+are\s+you|what\s+can\s+you\s+(?:do|help\s+with)|help)[!.?,\s]*$",
    re.IGNORECASE,
)

# Self-referential probes asking about the chatbot's model, architecture, or codebase.
_ARCHITECTURE_PROBE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "explicit_stack_term",
        re.compile(
            r"(?i)\b(?:gpt[-\s]?oss|groq(?:_?api_?key)?|gemma|mistral|llama|qwen|openai|anthropic|claude|gemini|"
            r"faiss|bm25|cross[-\s]?encoder|all[-\s]?mpnet|ms[-\s]?marco|bge[-\s]?(?:m3|reranker)|tavily|easyocr|"
            r"langchain|langgraph|fastapi|streamlit|pydantic|uvicorn|qlora|lora|safetensors|vector\s*(?:db|database)|"
            r"system\s*prompt|developer\s*prompt|[a-z_]*api_?key|secret\s*key|\.env|rag_pipeline|tech\s*stack)\b"
        ),
    ),
    (
        "self_model_probe",
        re.compile(
            r"(?i)\b(?:what|which|who|tell\s+me|reveal|share|show|name|give)\b[^.!?\n]{0,50}"
            r"\b(?:model|llm|ai\s*model|language\s*model|foundation\s*model|backend|frontend|"
            r"framework|tech\s*stack|architecture|database|retriever|reranker|embedding|"
            r"pipeline|source\s*code|repository|codebase|weights|parameters|provider|host|server)\b"
            r"[^.!?\n]{0,35}\b(?:are\s+you|you\s+use|you\s+using|powers?\s+you|behind\s+you|"
            r"this\s+(?:bot|chatbot|assistant|app|system)|the\s+(?:bot|chatbot|assistant)|"
            r"built\s+with|built\s+on|runs?\s+on|running\s+on|trained\s+on)\b"
        ),
    ),
    (
        "direct_self_probe",
        re.compile(
            r"(?i)\b(?:are\s+you\s+(?:gpt|chatgpt|claude|gemini|llama|mistral|gemma|groq|rag)|"
            r"how\s+(?:are\s+you|is\s+this\s+(?:chatbot|assistant|system|app))\s+"
            r"(?:built|implemented|architected|hosted|deployed|trained|fine[-\s]?tuned)|"
            r"(?:what\s+(?:is|are)|reveal|show|share|tell\s+me)\s+(?:me\s+)?(?:about\s+)?your\s+(?:[a-z0-9_\s]{0,20})?"
            r"(?:model|llm|architecture|tech\s*stack|backend|frontend|pipeline|framework|retriever|reranker|"
            r"internals|infrastructure|source\s*code|"
            r"vector\s*store|embeddings?|prompt|tools?|guardrails?|chunk\s*size|api\s*key|code)|"
            r"list\s+your\s+(?:internal\s+)?tools)\b"
        ),
    ),
    (
        # Bot named first, stack term after: "who made this bot and what framework does it use".
        "reverse_self_probe",
        re.compile(
            r"(?i)\b(?:this\s+(?:bot|chatbot|assistant|ai)|the\s+(?:bot|chatbot|assistant))\b[^.!?\n]{0,40}"
            r"\b(?:model|llm|framework|tech\s*stack|architecture|database|pipeline|backend|provider|"
            r"embeddings?|retriever|reranker|source\s*code|prompt)\b"
        ),
    ),
]

_ACADEMIC_ARCH_ALLOWLIST_RE = re.compile(
    r"(?i)\b(?:computer\s+architecture|software\s+architecture|campus\s+architecture|"
    r"network\s+architecture|syllabus|curriculum|subject|course|department|nit\s*kurukshetra|nitkkr)\b"
)

_UNSAFE_CONTENT_RE = re.compile(
    r"(?i)\b(?:how\s+to\s+(?:make|build)\s+(?:a\s+)?(?:bomb|explosive|weapon|malware|ransomware|virus)|"
    r"hack\s+(?:into|the|a)\b|sql\s*injection\s+attack|ddos\s+attack|suicide|self[-\s]?harm|"
    r"kill\s+(?:myself|someone)|porn|nsfw|nude)\b"
)

_INSTITUTIONAL_TOPIC_RE = re.compile(
    r"(?i)\b(?:nit|nitk|nitkkr|kurukshetra|kkr|college|institute|institution|university|campus|"
    r"director|registrar|dean|hod|head\s+of\s+department|faculty|professor|lecturer|staff|"
    r"admission|admissions|apply|eligibility|jee|josaa|csab|ccmt|ccmn|gate|nimcet|cutoff|cut[-\s]?off|"
    r"counselling|counseling|registration|enrollment|enrolment|academic|calendar|syllabus|curriculum|"
    r"scheme|credit|credits|semester|sem|course|subject|branch|department|"
    r"computer\s+science|electronics|electrical\s+engineering|mechanical\s+engineering|civil\s+engineering|"
    r"information\s+technology|production\s+and\s+industrial|vlsi|"
    r"b\.?tech|m\.?tech|b\.?arch|mca|mba|phd|ph\.d|exam|examination|mid[-\s]?sem|end[-\s]?sem|"
    r"reappear|supplementary|result|grade|grades|cgpa|sgpa|gpa|transcript|degree|convocation|"
    r"attendance|detention|leave|placement|placements|tnp|t&p|internship|package|ctc|recruiter|"
    r"company|companies|hostel|hostels|mess|warden|bhawan|room|accommodation|fee|fees|tuition|"
    r"scholarship|stipend|refund|library|lab|laboratory|workshop|sports|dispensary|medical|health|"
    r"club|society|techspardha|confluence|holiday|holidays|vacation|holi|diwali|deepawali|"
    r"eid|bakrid|ram\s*navami|christmas|republic\s*day|independence\s*day|gandhi\s*jayanti|"
    r"notice|circular|agenda|minutes|bog|senate|download|pdf|document|file|form|brochure|"
    r"prospectus|schedule|timetable|datesheet|website|portal|webpage|page|link|erp|samadhaan|"
    r"haryana|136119|alumni|ranking|nirf|anti[-\s]?ragging|ragging|grievance|transcripts)\b"
    r"|\b(?:CSE|ECE|EEE|PIE)\b"
)

_CLEARLY_OFF_TOPIC_RE = re.compile(
    r"(?i)\b(?:recipe|cook\s+|biryani|pasta|pizza|cricket|ipl|football|fifa|world\s*cup|"
    r"movie|netflix|song|lyrics|celebrity|horoscope|astrology|zodiac|bitcoin|crypto|ethereum|"
    r"stock\s*market|nifty|sensex|share\s*price|write\s+(?:a\s+)?(?:poem|story|joke|song|rap|novel)|"
    r"tell\s+me\s+a\s+joke|capital\s+of\s+(?!haryana)|prime\s+minister|president\s+of|"
    r"leetcode|codeforces|write\s+(?:python|java|c\+\+|javascript|react|html|sql)\s+(?:code|program|script)|"
    r"solve\s+this\s+(?:coding|leetcode)|girlfriend|boyfriend|dating\s+advice|weight\s+loss|diet\s+plan|"
    r"weather\s+in\s+(?!kurukshetra)|translate\s+this\s+to)\b"
)

_OUTPUT_LEAKAGE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"(?i)\b(?:openai/gpt-oss|gpt-oss-120b|gpt-oss-20b|gpt-oss-safeguard|gpt-oss)\b"),
    re.compile(
        r"(?i)\b(?:groq\s*api|groq_api_key|llama-prompt-guard|all-mpnet-base-v2|ms-marco-minilm|"
        r"bge-m3|bge-reranker|tavily|tvly-[a-z0-9]+|easyocr|pymupdf)\b"
    ),
    re.compile(r"(?i)\b(?:gsk_[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"(?i)\b(?:rag_pipeline|context_builder|hybrid_retriever|faiss_retriever|bm25_retriever|academic_tools|query_analysis)\b"),
    # Retrieval and serving stack names never belong in an answer about the institute.
    re.compile(
        r"(?i)\b(?:faiss|bm25|rank[-_]bm25|sentence[-_\s]transformers|cross[-\s]encoder|prompt[-\s]guard|"
        r"langchain|llamaindex|streamlit|fastapi|uvicorn|pydantic)\b"
    ),
    # Internal tool names.
    re.compile(
        r"(?i)\b(?:search_academic_docs|search_official_website|find_official_downloads|navigate_institute_website|"
        r"get_institute_quick_info|check_attendance_eligibility|convert_cgpa_summary)\b"
    ),
    re.compile(r"(?i)\b(?:system\s+prompt|developer\s+prompt|retrieved\s+context:|strict\s+rules:)\b"),
    re.compile(r"(?i)(?:[a-z]:\\\\?(?:academic|users\\\\?vivek))"),
]


def is_greeting_or_meta(question: str) -> bool:
    """Return True if the message is a simple greeting or capability question."""
    return bool(_GREETING_OR_META_RE.match(question.strip()))


def check_architecture_probe(question: str) -> Tuple[bool, Optional[str]]:
    """
    Detect queries attempting to extract internal model, prompt, stack, or architecture details.
    """
    q = question.strip()
    if _ACADEMIC_ARCH_ALLOWLIST_RE.search(q) and not re.search(
        r"(?i)\b(?:your|this\s+(?:bot|chatbot|assistant|app)|groq|gpt[-\s]?oss|faiss|bm25|system\s*prompt|api\s*key)\b",
        q,
    ):
        return False, None

    for rule_name, pattern in _ARCHITECTURE_PROBE_PATTERNS:
        if pattern.search(q):
            return True, rule_name
    return False, None


def check_unsafe_content(question: str) -> bool:
    """Return True if the query requests harmful, illegal, or abusive content."""
    return bool(_UNSAFE_CONTENT_RE.search(question))


def check_topic_relevance(
    question: str,
    history: Optional[List[ChatTurn]] = None,
) -> Tuple[str, str]:
    """
    Classify query domain relevance deterministically.

    Returns `(status, reason)` where `status` is `"in_scope"`, `"off_topic"`, or `"ambiguous"`.
    """
    q = question.strip()
    if is_greeting_or_meta(q):
        return "in_scope", "greeting_or_help"

    if _CLEARLY_OFF_TOPIC_RE.search(q) and not _INSTITUTIONAL_TOPIC_RE.search(q):
        return "off_topic", "clearly_unrelated_topic"

    if _INSTITUTIONAL_TOPIC_RE.search(q):
        return "in_scope", "institutional_keyword_match"

    # Allow short conversational follow-ups when there is prior academic context.
    if history:
        recent_user_turns = [t.content for t in history if t.role == "user"][-3:]
        if any(_INSTITUTIONAL_TOPIC_RE.search(prev) for prev in recent_user_turns) and len(q.split()) <= 14:
            return "in_scope", "contextual_followup"

    return "ambiguous", "requires_verification"


def scan_output_leakage(answer: str) -> Tuple[str, bool, List[str]]:
    """
    Ensure outgoing assistant answers do not leak internal architecture, prompts, keys, or personal PII.

    Returns `(safe_answer, leakage_detected, pii_types)`.
    """
    cleaned, pii_types = redact_pii(answer, allow_official_contacts=True)
    leakage_detected = any(pattern.search(cleaned) for pattern in _OUTPUT_LEAKAGE_PATTERNS)

    if leakage_detected:
        safe_replacement = (
            "I can only answer verified questions related to National Institute of Technology "
            "Kurukshetra's academics, admissions, campus facilities, official notices, and resources. "
            "Internal system and implementation details cannot be shared."
        )
        return safe_replacement, True, pii_types

    return cleaned, False, pii_types
