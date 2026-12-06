"""Embeddable website widget: guest sessions, static assets, and abuse limits for anonymous visitors."""

import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main
from backend.identity import verify_owner
from backend.state import container
from backend.store import AppStore
from config import settings
from test_feedback_and_storage import _FakePipeline


@pytest.fixture()
def anon(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "store", AppStore(tmp_path / "widget.db"))
    monkeypatch.setattr(container, "pipeline", _FakePipeline())
    return TestClient(backend_main.app, raise_server_exceptions=False)


def _session(client) -> dict:
    resp = client.post("/api/session")
    assert resp.status_code == 200
    return resp.json()


def test_guest_session_is_signed_and_usable(anon):
    sess = _session(anon)
    assert sess["owner_id"].startswith("web-") and verify_owner(sess["owner_id"], sess["signature"])
    headers = {"X-Owner-Id": sess["owner_id"], "X-Owner-Signature": sess["signature"]}
    body = anon.post("/api/chat", json={"question": "What is the attendance rule?"}, headers=headers).json()
    assert body["message_id"] and body["tools_used"] == []
    convs = anon.get("/api/conversations", headers=headers).json()
    assert [c["id"] for c in convs] == [body["conversation_id"]]
    # Another visitor's session cannot see it.
    other = _session(anon)
    other_headers = {"X-Owner-Id": other["owner_id"], "X-Owner-Signature": other["signature"]}
    assert anon.get("/api/conversations", headers=other_headers).json() == []


def test_sessions_are_unique(anon):
    assert _session(anon)["owner_id"] != _session(anon)["owner_id"]


def test_session_endpoint_can_be_disabled(anon, monkeypatch):
    monkeypatch.setattr(settings, "public_widget_enabled", False)
    assert anon.post("/api/session").status_code == 404


def test_session_creation_is_rate_limited_per_ip(anon, monkeypatch):
    monkeypatch.setattr(settings, "session_rate_limit_per_minute", 2)
    codes = [anon.post("/api/session").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_chat_has_a_per_ip_ceiling_across_fresh_identities(anon, monkeypatch):
    """Minting new guest identities must not bypass the chat limit."""
    monkeypatch.setattr(settings, "chat_ip_rate_limit_per_minute", 2)
    codes = []
    for _ in range(3):
        s = _session(anon)
        headers = {"X-Owner-Id": s["owner_id"], "X-Owner-Signature": s["signature"]}
        codes.append(anon.post("/api/chat", json={"question": "Attendance rule?"}, headers=headers).status_code)
    assert codes == [200, 200, 429]


def test_widget_assets_are_served_for_cross_origin_embedding(anon):
    js = anon.get("/widget/assistant-widget.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert js.headers["cross-origin-resource-policy"] == "cross-origin"
    css = anon.get("/widget/assistant-widget.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    # API responses stay same-origin and uncached.
    api = anon.get("/api/quick-questions")
    assert api.headers["cross-origin-resource-policy"] == "same-origin"
    assert "no-store" in api.headers.get("cache-control", "")


def test_cors_preflight_allows_listed_origins_only(anon):
    if not settings.cors_origins:
        pytest.skip("no CORS origins configured")
    origin = settings.cors_origins[0]
    ok = anon.options("/api/me/data", headers={
        "Origin": origin, "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": "x-owner-id,x-owner-signature"})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == origin
    assert "DELETE" in ok.headers["access-control-allow-methods"]
    evil = anon.options("/api/me/data", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "DELETE"})
    assert "access-control-allow-origin" not in evil.headers


def test_widget_source_never_builds_unsafe_links():
    """Static checks on the widget: it escapes before rendering and only allows http(s) links."""
    source = (backend_main._WIDGET_DIR / "assistant-widget.js").read_text(encoding="utf-8")
    assert 'x.protocol === "https:" || x.protocol === "http:"' in source
    assert "markdown(src)" in source and "esc(src)" in source
    for name in ("gpt-oss", "groq", "faiss", "bm25", "bge", "fastapi"):
        assert name not in source.lower(), name
    assert 'style="' not in source and "style:" not in source  # no inline style attributes (strict CSP)
