"""
Live search restricted to official institute domains.

Provider order:
  1. Tavily Search API (`TAVILY_API_KEY`) with `include_domains` = official domains.
  2. Key-less fallback: the institute website's own search feed
     (`https://<domain>/search/<query>/feed/rss2/`), with the top hits fetched and reduced to
     their main content.

Every returned URL is re-checked against the allowed domains, results are cached for a short
TTL, and failures degrade to an empty list (the assistant then says it could not verify).
"""

import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import httpx

from config import settings

logger = logging.getLogger(__name__)

_TAVILY_URL = "https://api.tavily.com/search"
_USER_AGENT = "Mozilla/5.0 (compatible; CampusAssistant/1.0)"
_MAX_CONTENT_CHARS = 1800


def _allowed(url: str, domains: List[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def _iso_date(value: str) -> str:
    if not value:
        return ""
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        return value[:10]
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        return ""


class OfficialWebSearch:
    """Domain-restricted web search with Tavily primary and site-search fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        domains: Optional[List[str]] = None,
        timeout: float = settings.web_search_timeout_seconds,
        cache_ttl: int = settings.web_search_cache_ttl_seconds,
        http_client: Optional[httpx.Client] = None,
    ):
        self.api_key = (api_key if api_key is not None else settings.tavily_api_key.get_secret_value()).strip()
        self.domains = [d.lower().strip() for d in (domains or settings.web_search_domains) if d.strip()]
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self._client = http_client or httpx.Client(
            timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True
        )
        self._cache: Dict[Tuple[str, int], Tuple[float, List[Dict[str, Any]]]] = {}

    @property
    def provider(self) -> str:
        return "tavily" if self.api_key else "site_search"

    # ------------------------------------------------------------------ public

    def search(self, query: str, max_results: int = settings.web_search_max_results) -> List[Dict[str, Any]]:
        query = re.sub(r"\s+", " ", query or "").strip()[:300]
        if not query or not self.domains:
            return []
        key = (query.lower(), max_results)
        cached = self._cache.get(key)
        if cached and time.time() - cached[0] < self.cache_ttl:
            return cached[1]

        results: List[Dict[str, Any]] = []
        if self.api_key:
            results = self._search_tavily(query, max_results)
        if not results:
            results = self._search_site_feed(query, max_results)

        results = [r for r in results if _allowed(r.get("url", ""), self.domains)][:max_results]
        self._cache[key] = (time.time(), results)
        return results

    # --------------------------------------------------------------- providers

    def _search_tavily(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        try:
            resp = self._client.post(
                _TAVILY_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "query": query,
                    "search_depth": "basic",
                    "max_results": max_results,
                    "include_domains": self.domains,
                    "include_answer": False,
                    "include_raw_content": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("Primary web search failed: %s", type(exc).__name__)
            return []

        out = []
        for item in data.get("results", []):
            url = item.get("url", "")
            content = (item.get("content") or "").strip()
            if not url or not content:
                continue
            out.append(
                {
                    "title": (item.get("title") or url).strip(),
                    "url": url,
                    "text": content[:_MAX_CONTENT_CHARS],
                    "doc_date": _iso_date(item.get("published_date") or ""),
                    "relevance": float(item.get("score") or 0.0),
                    "origin": "web",
                }
            )
        return out

    def _search_site_feed(self, query: str, max_results: int, fetch_pages: int = 2) -> List[Dict[str, Any]]:
        domain = self.domains[0]
        feed_url = f"https://{domain}/search/{quote(query)}/feed/rss2/"
        try:
            resp = self._client.get(feed_url)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception as exc:
            logger.warning("Site search fallback failed: %s", type(exc).__name__)
            return []

        items = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not link:
                continue
            description = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
            items.append(
                {
                    "title": title or link,
                    "url": link,
                    "text": re.sub(r"\s+", " ", description).strip()[:_MAX_CONTENT_CHARS],
                    "doc_date": _iso_date(item.findtext("pubDate") or ""),
                    "relevance": 0.0,
                    "origin": "web",
                }
            )
            if len(items) >= max_results:
                break

        for r in items:
            r["title"] = html.unescape(r["title"])
            r["text"] = html.unescape(r["text"])

        # The feed only carries short excerpts; fetch the top pages' main content in parallel.
        from ingestion.extract_data import html_main_text

        def enrich(result: Dict[str, Any]) -> None:
            if result["url"].lower().endswith(".pdf"):
                return
            try:
                page = self._client.get(result["url"])
                if page.status_code == 200 and "html" in page.headers.get("content-type", ""):
                    main = html_main_text(page.text)
                    if len(main) > len(result["text"]):
                        result["text"] = main[:_MAX_CONTENT_CHARS]
            except Exception:
                return

        with ThreadPoolExecutor(max_workers=max(1, fetch_pages)) as pool:
            list(pool.map(enrich, items[:fetch_pages]))
        return [r for r in items if r["text"] or r["title"]]
