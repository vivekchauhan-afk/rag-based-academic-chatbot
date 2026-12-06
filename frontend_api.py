"""HTTP client used by the Streamlit frontend. Every backend call goes through here."""

import hashlib
import json
import os
from typing import Any, Dict, Iterator, List, Optional

import httpx

from config import settings
from frontend_auth import identity_headers

_TIMEOUT = float(settings.api_timeout_seconds)


def backend_url() -> str:
    return (os.environ.get("BACKEND_URL") or settings.backend_url).rstrip("/")


def stable_key(*parts: Any) -> str:
    """Process-independent widget key (Python's hash() changes between runs)."""
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------- public endpoints

def fetch_health() -> Optional[Dict[str, Any]]:
    try:
        resp = httpx.get(f"{backend_url()}/health", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and "indexed_chunks" in data:
                return data
    except httpx.HTTPError:
        return None
    return None


def fetch_quick_questions() -> List[str]:
    try:
        resp = httpx.get(f"{backend_url()}/api/quick-questions", timeout=5.0)
        resp.raise_for_status()
        return list(resp.json().get("quick_questions", []))
    except httpx.HTTPError:
        return []


def fetch_updates(limit: int = 5) -> List[Dict[str, Any]]:
    """Recently added or changed official documents (empty when the refresh job has not run yet)."""
    try:
        resp = httpx.get(f"{backend_url()}/api/updates", params={"limit": limit}, timeout=5.0)
        resp.raise_for_status()
        return [u for u in resp.json().get("updates", []) if isinstance(u, dict)]
    except (httpx.HTTPError, ValueError):
        return []


def search_downloads(query: str, limit: int = 8) -> httpx.Response:
    return httpx.get(f"{backend_url()}/api/downloads/search", params={"q": query, "limit": limit}, timeout=15.0)


def search_navigation(query: str, limit: int = 8) -> httpx.Response:
    return httpx.get(f"{backend_url()}/api/navigation/search", params={"q": query, "limit": limit}, timeout=15.0)


def post_tool(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    resp = httpx.post(f"{backend_url()}{path}", json=payload, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


# ------------------------------------------------- identity-scoped endpoints

def list_conversations() -> List[Dict[str, Any]]:
    try:
        resp = httpx.get(f"{backend_url()}/api/conversations", headers=identity_headers(), timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return []


def get_messages(conversation_id: str) -> List[Dict[str, Any]]:
    resp = httpx.get(
        f"{backend_url()}/api/conversations/{conversation_id}/messages",
        headers=identity_headers(),
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def delete_conversation(conversation_id: str) -> None:
    httpx.delete(f"{backend_url()}/api/conversations/{conversation_id}", headers=identity_headers(), timeout=5.0)


def export_my_data() -> Dict[str, Any]:
    resp = httpx.get(f"{backend_url()}/api/me/export", headers=identity_headers(), timeout=30.0)
    resp.raise_for_status()
    return resp.json()


def erase_my_data() -> Dict[str, Any]:
    resp = httpx.delete(f"{backend_url()}/api/me/data", headers=identity_headers(), timeout=30.0)
    resp.raise_for_status()
    return resp.json()


def _clean_history(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    turns = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    return turns[-(settings.max_history_turns * 2):]


def stream_chat(
    question: str,
    history: List[Dict[str, Any]],
    conversation_id: Optional[str],
    session_id: Optional[str],
) -> Iterator[Dict[str, Any]]:
    """Yield NDJSON events from `/api/chat/stream` (status, token, replace, final, error)."""
    payload = {
        "question": question,
        "history": _clean_history(history),
        "session_id": session_id,
        "conversation_id": conversation_id,
    }
    timeout = httpx.Timeout(_TIMEOUT, connect=5.0)
    with httpx.stream(
        "POST", f"{backend_url()}/api/chat/stream", json=payload, headers=identity_headers(), timeout=timeout
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.strip():
                yield json.loads(line)


def submit_feedback(message_id: int, rating: str, reason: str = "", comment: str = "") -> bool:
    try:
        resp = httpx.post(
            f"{backend_url()}/api/feedback",
            json={"message_id": message_id, "rating": rating, "reason": reason, "comment": comment},
            headers=identity_headers(),
            timeout=8.0,
        )
        return resp.status_code == 201
    except httpx.HTTPError:
        return False


def submit_report(category: str, description: str, message_id: Optional[int]) -> Optional[int]:
    try:
        resp = httpx.post(
            f"{backend_url()}/api/reports",
            json={"message_id": message_id, "category": category, "description": description},
            headers=identity_headers(),
            timeout=8.0,
        )
        if resp.status_code == 201:
            return int(resp.json()["id"])
    except httpx.HTTPError:
        return None
    return None
