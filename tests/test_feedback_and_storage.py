"""Storage, ownership, feedback, reports, rate limits, privacy endpoints and production safeguards."""

import json
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend import main as backend_main
from backend.identity import sign_owner, verify_owner
from backend.state import container
from backend.store import AppStore, scrub_free_text
from config import settings
from guardrails.service import GuardrailManager
from identity_helpers import identity_headers
from schemas.chat import ChatResponse, SourceItem, ToolExecutionTrace

ALICE = "alice-owner-0001"
BOB = "bob-owner-00002"


class _FakePipeline:
    knowledge_base_ready = True
    metadata = []
    document_urls = []
    navigation_pages = []

    def __init__(self):
        self.guardrails = GuardrailManager(groq_client=None)
        self.guardrails._groq_client = None

    def ask(self, question, history=None, session_id=None):
        return ChatResponse(
            answer="The minimum attendance is 75% [1].",
            sources=[SourceItem(source="rules.pdf", page=1, score=4.0, url="https://nitkkr.ac.in/rules.pdf",
                                snippet="Minimum 75%.", citation=1)],
            tools_used=[ToolExecutionTrace(tool_name="search_academic_docs", arguments={"query": question}, result_count=1)],
            guardrail_status="safe",
            confidence=0.9,
            intent="information",
        )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    store = AppStore(tmp_path / "test.db")
    monkeypatch.setattr(container, "store", store)
    monkeypatch.setattr(container, "pipeline", _FakePipeline())
    monkeypatch.setattr(settings, "admin_token", SecretStr("test-admin-token-0123456789abcdef"))
    # Generous limits so endpoint tests do not trip the limiter (limiter is tested separately).
    monkeypatch.setattr(settings, "owner_rate_limit_per_minute", 10_000)
    monkeypatch.setattr(settings, "rate_limit_per_minute", 10_000)
    return TestClient(backend_main.app, raise_server_exceptions=False, headers=identity_headers(ALICE))


def _as(owner: str) -> dict:
    return identity_headers(owner)


# ----------------------------------------------------------------- identity

def test_identity_signature_verifies_only_for_matching_owner():
    sig = sign_owner(ALICE)
    assert verify_owner(ALICE, sig)
    assert not verify_owner(BOB, sig)
    assert not verify_owner(ALICE, "")
    assert not verify_owner("short", sig)


def test_requests_without_valid_identity_are_rejected(client):
    assert client.get("/api/conversations", headers={"X-Owner-Id": ALICE, "X-Owner-Signature": "forged"}).status_code == 401
    anonymous = TestClient(backend_main.app, raise_server_exceptions=False)
    assert anonymous.get("/api/conversations").status_code == 401


def test_owner_cannot_read_or_delete_another_owners_conversation(client):
    body = client.post("/api/chat", json={"question": "What is the attendance rule?"}).json()
    cid = body["conversation_id"]
    bob_headers = _as(BOB)
    assert client.get("/api/conversations", headers=bob_headers).json() == []
    assert client.get(f"/api/conversations/{cid}/messages", headers=bob_headers).status_code == 404
    assert client.delete(f"/api/conversations/{cid}", headers=bob_headers).status_code == 404
    # Bob cannot rate or report Alice's answer either.
    assert client.post("/api/feedback", json={"message_id": body["message_id"], "rating": "up"},
                       headers=bob_headers).status_code == 404
    assert client.post("/api/reports", json={"message_id": body["message_id"], "category": "other",
                                             "description": "Not my answer to report."},
                       headers=bob_headers).status_code == 404
    # Alice still sees her conversation.
    assert client.get(f"/api/conversations/{cid}/messages").status_code == 200


# ------------------------------------------------------------ store level

def test_scrub_masks_email_and_indian_mobile():
    cleaned = scrub_free_text("Mail student.one@nitkkr.ac.in or call 9876543210 please")
    assert "student.one" not in cleaned and "9876543210" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned and "[REDACTED_PHONE]" in cleaned


def test_exchange_round_trip_and_cascade_delete(tmp_path):
    store = AppStore(tmp_path / "s.db")
    cid, mid = store.add_exchange(ALICE, None, "What is the hostel fee?", {"answer": "Rs 1000", "sources": []})
    messages = store.get_messages(ALICE, cid)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["id"] == mid and messages[1]["payload"]["answer"] == "Rs 1000"
    assert store.delete_conversation(ALICE, cid) is True
    assert store.get_messages(ALICE, cid) is None


def test_feedback_upserts_one_row_per_message(tmp_path):
    store = AppStore(tmp_path / "f.db")
    _, mid = store.add_exchange(ALICE, None, "Q?", {"answer": "A"})
    store.upsert_feedback(ALICE, mid, "down", "incorrect", "")
    store.upsert_feedback(ALICE, mid, "down", "outdated", "call 9876543210")
    assert store.feedback_summary() == {"total": 1, "up": 0, "down": 1, "down_reasons": {"outdated": 1}}


def test_status_check_constraint_rejects_unknown_values(tmp_path):
    store = AppStore(tmp_path / "c.db")
    store.add_report(ALICE, None, "other", "a valid description here")
    report_id = store.list_reports()[0]["id"]
    assert store.set_report_status(report_id, "resolved") is True
    with pytest.raises(sqlite3.IntegrityError):
        store.set_report_status(report_id, "not-a-status")


def test_erase_owner_removes_only_that_owners_data(tmp_path):
    store = AppStore(tmp_path / "e.db")
    _, a_msg = store.add_exchange(ALICE, None, "Alice question", {"answer": "A"})
    store.add_exchange(BOB, None, "Bob question", {"answer": "B"})
    store.upsert_feedback(ALICE, a_msg, "up", "", "")
    store.add_report(ALICE, a_msg, "other", "Alice report text here")
    removed = store.delete_owner_data(ALICE)
    assert removed == {"conversations": 1, "feedback": 1, "reports": 1}
    assert store.list_conversations(BOB)  # Bob's data is untouched
    assert store.list_conversations(ALICE) == []


def test_purge_removes_old_conversations_and_closed_reports(tmp_path):
    store = AppStore(tmp_path / "p.db")
    cid, _ = store.add_exchange(ALICE, None, "Old question", {"answer": "A"})
    store.add_report(ALICE, None, "other", "Old resolved report text")
    report_id = store.list_reports()[0]["id"]
    store.set_report_status(report_id, "resolved")
    # Backdate everything beyond the retention window.
    store._conn.execute("UPDATE conversations SET updated_at = '2000-01-01T00:00:00+00:00'")
    store._conn.execute("UPDATE reports SET created_at = '2000-01-01T00:00:00+00:00'")
    removed = store.purge_older_than(30)
    assert removed == {"conversations": 1, "reports": 1}
    assert store.purge_older_than(0) == {"conversations": 0, "reports": 0}


def test_database_rate_limit_counts_across_store_instances(tmp_path):
    path = tmp_path / "rl.db"
    first, second = AppStore(path), AppStore(path)
    assert [first.hit_rate_limit("bucket", 2) for _ in range(2)] == [True, True]
    assert second.hit_rate_limit("bucket", 2) is False  # a second worker sees the same counter


def test_unwritable_database_folder_fails_with_the_fix(tmp_path, monkeypatch):
    # A bind-mounted folder that Docker created as root on a Linux host is read-only for the service user.
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: False if p == tmp_path else real_access(p, mode))
    with pytest.raises(PermissionError, match="chown -R 10001:10001"):
        AppStore(tmp_path / "app.db")


def test_backup_is_a_readable_copy(tmp_path):
    store = AppStore(tmp_path / "src.db")
    store.add_exchange(ALICE, None, "Backup me", {"answer": "A"})
    dest = tmp_path / "backups" / "copy.db"
    store.backup_to(dest)
    copy = AppStore(dest)
    assert copy.list_conversations(ALICE)[0]["title"] == "Backup me"


def test_migrates_version_one_database(tmp_path):
    path = tmp_path / "v1.db"
    raw = sqlite3.connect(str(path))
    raw.executescript(
        """
        CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL);
        INSERT INTO conversations VALUES ('legacy-conv-1', 'Old chat', '2026-01-01', '2026-01-01');
        """
    )
    raw.commit()
    raw.close()
    store = AppStore(path)
    assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert store.list_conversations(ALICE) == []  # legacy rows are not visible to real owners
    assert store._conn.execute("SELECT owner_id FROM conversations").fetchone()[0] == "legacy"


# ------------------------------------------------------------- API level

def test_chat_persists_and_returns_ids(client):
    resp = client.post("/api/chat", json={"question": "What is the attendance rule?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["conversation_id"] and isinstance(body["message_id"], int)
    assert client.get("/api/conversations").json()[0]["id"] == body["conversation_id"]
    messages = client.get(f"/api/conversations/{body['conversation_id']}/messages").json()
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["payload"]["sources"][0]["source"] == "rules.pdf"


def test_stream_endpoint_persists_and_sends_ids(client, monkeypatch):
    def fake_stream(question, history=None, session_id=None):
        yield {"type": "status", "text": "Searching official documents..."}
        yield {"type": "token", "text": "Attendance is 75%."}
        yield {"type": "final", "response": ChatResponse(answer="Attendance is 75%.", guardrail_status="safe")}

    monkeypatch.setattr(container.pipeline, "ask_stream", fake_stream, raising=False)
    resp = client.post("/api/chat/stream", json={"question": "Attendance rule?"})
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    final = events[-1]["response"]
    assert events[0]["type"] == "status"
    assert final["conversation_id"] and isinstance(final["message_id"], int)
    stored = client.get(f"/api/conversations/{final['conversation_id']}/messages").json()
    assert stored[-1]["id"] == final["message_id"]


def test_feedback_accepted_for_own_assistant_answer_only(client):
    body = client.post("/api/chat", json={"question": "Attendance?"}).json()
    assert client.post("/api/feedback", json={"message_id": body["message_id"], "rating": "up"}).status_code == 201
    assert client.post("/api/feedback", json={"message_id": 999999, "rating": "down"}).status_code == 404
    assert client.post("/api/feedback", json={"message_id": body["message_id"], "rating": "meh"}).status_code == 422


def test_report_requires_meaningful_description(client):
    assert client.post("/api/reports", json={"category": "other", "description": "bad"}).status_code == 422
    ok = client.post("/api/reports", json={"category": "broken_link", "description": "The calendar link returns 404."})
    assert ok.status_code == 201 and ok.json()["status"] == "open"


def test_admin_endpoints_require_token(client):
    assert client.get("/api/admin/reports").status_code == 403
    assert client.get("/api/admin/reports", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.get("/api/admin/reports", headers={"X-Admin-Token": "test-admin-token-0123456789abcdef"}).status_code == 200


def test_admin_can_update_report_status(client):
    client.post("/api/reports", json={"category": "other", "description": "Something is off on this page."})
    headers = {"X-Admin-Token": "test-admin-token-0123456789abcdef"}
    report_id = client.get("/api/admin/reports", headers=headers).json()[0]["id"]
    resp = client.patch(f"/api/admin/reports/{report_id}", json={"status": "resolved"}, headers=headers)
    assert resp.status_code == 200 and resp.json()["status"] == "resolved"


def test_delete_conversation_endpoint(client):
    cid = client.post("/api/chat", json={"question": "Hostel rules?"}).json()["conversation_id"]
    assert client.delete(f"/api/conversations/{cid}").status_code == 204
    assert client.get(f"/api/conversations/{cid}/messages").status_code == 404


def test_invalid_conversation_id_rejected(client):
    assert client.get("/api/conversations/bad%20id%21%21/messages").status_code == 422


def test_privacy_export_and_erasure(client):
    client.post("/api/chat", json={"question": "Export me please"})
    export = client.get("/api/me/export").json()
    assert len(export["conversations"]) == 1
    assert export["conversations"][0]["messages"]
    erased = client.delete("/api/me/data").json()
    assert erased["erased"]["conversations"] == 1
    assert client.get("/api/conversations").json() == []


def test_http_client_request_urls_are_not_logged():
    import logging

    from backend.observability import configure_logging

    configure_logging()
    for name in ("httpx", "httpcore", "urllib3"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING, name


def test_security_headers_and_request_id(client):
    resp = client.get("/health")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "no-referrer"
    assert resp.headers["X-Request-ID"]
    echoed = client.get("/health", headers={"X-Request-ID": "abc-12345678"})
    assert echoed.headers["X-Request-ID"] == "abc-12345678"


def test_oversized_request_is_rejected(client):
    # Default limit is 16 KiB; send a real body that exceeds it.
    resp = client.post("/api/chat", json={"question": "x" * (settings.max_request_bytes + 100)})
    assert resp.status_code == 413


def test_liveness_and_readiness(client, monkeypatch):
    assert client.get("/health/live").json() == {"status": "alive"}
    assert client.get("/health/ready").status_code == 200
    monkeypatch.setattr(container.pipeline, "knowledge_base_ready", False, raising=False)
    assert client.get("/health/ready").status_code == 503  # running, but cannot answer from documents
    monkeypatch.setattr(container.pipeline, "knowledge_base_ready", True, raising=False)
    monkeypatch.setattr(container, "store", None)
    assert client.get("/health/ready").status_code == 503


def test_rate_limit_returns_429_per_owner(client, monkeypatch):
    monkeypatch.setattr(settings, "owner_rate_limit_per_minute", 2)
    statuses = [client.post("/api/chat", json={"question": f"Question number {i} about hostels"}).status_code for i in range(3)]
    assert statuses[:2] == [200, 200] and statuses[2] == 429
    # A different owner has its own quota.
    assert client.post("/api/chat", json={"question": "Hostel question from Bob"}, headers=_as(BOB)).status_code == 200


# ------------------------------------------------------ production safeguards

def test_production_configuration_is_enforced(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "auth_mode", "guest")
    monkeypatch.setattr(settings, "frontend_signing_secret", SecretStr(""))
    monkeypatch.setattr(settings, "cors_origins", ["*"])
    with pytest.raises(RuntimeError) as err:
        settings.validate_production()
    message = str(err.value)
    assert "FRONTEND_SIGNING_SECRET" in message and "CORS_ORIGINS" in message


def test_production_accepts_secure_configuration(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "auth_mode", "oidc")
    monkeypatch.setattr(settings, "frontend_signing_secret", SecretStr("x" * 40))
    monkeypatch.setattr(settings, "admin_token", SecretStr(""))
    monkeypatch.setattr(settings, "cors_origins", ["https://assistant.nitkkr.ac.in"])
    settings.validate_production()  # no exception


def test_internal_tool_traces_are_stored_but_never_returned(client):
    body = client.post("/api/chat", json={"question": "What is the attendance rule?"}).json()
    assert body["tools_used"] == []
    assert body["intent"] == "information"
    messages = client.get(f"/api/conversations/{body['conversation_id']}/messages").json()
    assert "tools_used" not in messages[-1]["payload"]
    export = client.get("/api/me/export").json()
    assert "tools_used" not in json.dumps(export)
    # The trace is still kept server-side for debugging answers that receive negative feedback.
    stored = container.store.get_messages(ALICE, body["conversation_id"])
    assert stored[-1]["payload"]["tools_used"][0]["tool_name"] == "search_academic_docs"


def test_public_health_does_not_name_the_stack(client):
    # (The uvicorn "server" header is disabled with --no-server-header in the deployment command.)
    text = client.get("/health").text.lower()
    for term in ("fastapi", "faiss", "groq", "bge", "streamlit"):
        assert term not in text
