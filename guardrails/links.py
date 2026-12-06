"""
Output link guardrail: only official institute URLs may appear in an answer, and (when the request's
evidence is supplied) only URLs that actually appeared in that evidence.

A model can hallucinate a plausible URL (e.g. a non-existent page on the official domain, which would
404), and an injected web page can try to plant a phishing link. Markdown links that fail the check
keep their text but lose the link; bare URLs are replaced. Non-http(s) schemes (javascript:, data:,
file:) are always removed. The site's home page is always allowed.
"""

import re
from typing import AbstractSet, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse

from config import settings

_MD_LINK = re.compile(r"\[([^\]\n]{1,300})\]\(\s*<?((?:[^()\s<>]|\([^()\s]*\))+)>?(?:\s+\"[^\"]*\")?\s*\)")
_BARE_URL = re.compile(r"(?<![\(\[<\"'=])\b((?:https?|ftp|file|javascript|data):[^\s<>\")\]]+)", re.I)
_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"'\])]+", re.I)
# Characters that end a sentence or close markdown emphasis right after a URL ("see https://x/**").
_URL_TRAILERS = ".,;:!?*_~`'"


def normalize_url(url: str) -> str:
    """Comparable form of a URL: host without www., path without trailing slash, query kept, no fragment."""
    try:
        parsed = urlparse(str(url).strip())
    except ValueError:
        return ""
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return ""
    path = parsed.path.rstrip("/")
    return f"{host}{path}" + (f"?{parsed.query}" if parsed.query else "")


def urls_in(text: str) -> Set[str]:
    """Normalized URLs mentioned anywhere in `text` (tool payloads, passage text, ...)."""
    return {n for n in (normalize_url(u.rstrip(_URL_TRAILERS)) for u in _URL_IN_TEXT.findall(text or "")) if n}


def _is_site_root(url: str) -> bool:
    try:
        return urlparse(url.strip()).path in ("", "/")
    except ValueError:
        return False


def allowed_domains() -> List[str]:
    hosts = {d.lower().strip() for d in settings.web_search_domains if d.strip()}
    site_host = (urlparse(settings.college_website).hostname or "").lower()
    if site_host:
        hosts.add(site_host[4:] if site_host.startswith("www.") else site_host)
    return sorted(hosts)


def is_official_url(url: str, domains: Iterable[str] = ()) -> bool:
    domains = list(domains) or allowed_domains()
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def enforce_official_links(
    text: str, domains: Iterable[str] = (), known: Optional[AbstractSet[str]] = None
) -> Tuple[str, int]:
    """Return (cleaned_text, removed_count).

    `known`: normalized URLs from the request's evidence. When given, an official URL must also be one
    of them (or the site home page) to survive; this removes links the model made up.
    """
    domains = list(domains) or allowed_domains()
    removed = 0

    def _ok(url: str) -> bool:
        if not is_official_url(url, domains):
            return False
        return known is None or _is_site_root(url) or normalize_url(url) in known

    def _md(match: re.Match) -> str:
        nonlocal removed
        label, url = match.group(1), match.group(2)
        if _ok(url):
            return match.group(0)
        removed += 1
        return label

    def _bare(match: re.Match) -> str:
        nonlocal removed
        url = match.group(1).rstrip(_URL_TRAILERS)
        trailing = match.group(1)[len(url):]
        if _ok(url):
            return match.group(0)
        removed += 1
        return "[link removed]" + trailing

    cleaned = _MD_LINK.sub(_md, text or "")
    cleaned = _BARE_URL.sub(_bare, cleaned)
    return cleaned, removed
