"""
SQLite persistence for conversations, messages, feedback, problem reports and rate-limit counters.

Design notes:
* Every user-owned row carries `owner_id`. All user-facing queries filter on it, so one user can
  never read or change another user's conversation, feedback or report.
* SQLite runs in WAL mode with a busy timeout, which supports several worker processes on one host.
  Moving to PostgreSQL later only changes this module.
* `user_version` tracks the schema; `_migrate` upgrades older databases in place.
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from guardrails.pii import redact_pii

SCHEMA_VERSION = 2

_SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    owner_id    TEXT NOT NULL,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id, updated_at);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    payload_json    TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id  INTEGER NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    owner_id    TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    reason      TEXT NOT NULL DEFAULT '',
    comment     TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id   INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    owner_id     TEXT NOT NULL,
    category     TEXT NOT NULL,
    description  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open'
                 CHECK (status IN ('open', 'reviewing', 'resolved', 'dismissed')),
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_status ON reports(status, id);
CREATE TABLE IF NOT EXISTS rate_limits (
    bucket       TEXT NOT NULL,
    window_start INTEGER NOT NULL,
    hits         INTEGER NOT NULL,
    PRIMARY KEY (bucket, window_start)
);
"""



def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _now() -> str:
    return _now_dt().isoformat(timespec="seconds")


def scrub_free_text(text: str) -> str:
    """Mask personal data in user-written text before it is stored.

    Uses the same detectors as the input guardrail: Aadhaar, PAN, payment cards (Luhn-checked), SSNs,
    API keys/passwords, e-mail addresses and mobile numbers. Questions that were blocked for containing
    such data are stored in this masked form too, never verbatim.
    """
    cleaned, _ = redact_pii(text or "", allow_official_contacts=False)
    return cleaned.strip()


class AppStore:
    """Thread-safe SQLite store. One connection guarded by a lock per process."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # WAL mode creates -wal/-shm files next to the database, so the folder itself must be writable.
        # Fail with the fix spelled out instead of SQLite's bare "unable to open database file".
        if not os.access(path.parent, os.W_OK):
            raise PermissionError(
                f"The database folder '{path.parent}' is not writable by the service user. "
                "Give that user write access; with Docker on Linux run once on the host: "
                "sudo chown -R 10001:10001 storage processed vector_db data"
            )
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 15000")
        with self._lock:
            self._migrate()

    # ------------------------------------------------------------- migrations

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = {r["name"] for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "conversations" in existing:
                cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(conversations)")}
                if "owner_id" not in cols:
                    # Version 1 data (single shared history) is assigned to a reserved legacy owner.
                    self._conn.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'")
            for statement in [s.strip() for s in _SCHEMA_V2.split(";") if s.strip()]:
                self._conn.execute(statement)
            if "feedback" in existing:
                fcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(feedback)")}
                if "owner_id" not in fcols:
                    self._conn.execute("ALTER TABLE feedback ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'")
            if "reports" in existing:
                rcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(reports)")}
                if "owner_id" not in rcols:
                    self._conn.execute("ALTER TABLE reports ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'")
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------ conversations

    def _owns_conversation(self, owner_id: str, conversation_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?", (conversation_id, owner_id)
        ).fetchone()
        return row is not None

    def list_conversations(self, owner_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE owner_id = ? ORDER BY updated_at DESC LIMIT ?",
                (owner_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_messages(self, owner_id: str, conversation_id: str) -> Optional[List[Dict[str, Any]]]:
        """Messages oldest first, or None when the conversation does not exist for this owner."""
        with self._lock:
            if not self._owns_conversation(owner_id, conversation_id):
                return None
            rows = self._conn.execute(
                """
                SELECT m.id, m.role, m.content, m.payload_json, m.created_at,
                       f.rating AS feedback_rating, COALESCE(f.reason, '') AS feedback_reason
                FROM messages m
                LEFT JOIN feedback f ON f.message_id = m.id
                WHERE m.conversation_id = ?
                ORDER BY m.id
                """,
                (conversation_id,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
            out.append(item)
        return out

    def delete_conversation(self, owner_id: str, conversation_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM conversations WHERE id = ? AND owner_id = ?", (conversation_id, owner_id)
            )
        return cur.rowcount > 0

    def add_exchange(
        self,
        owner_id: str,
        conversation_id: Optional[str],
        question: str,
        answer_payload: Dict[str, Any],
    ) -> tuple[str, int]:
        """Store a question and its answer. Unknown or foreign conversation ids start a new conversation."""
        now = _now()
        question = scrub_free_text(question)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if conversation_id is None or not self._owns_conversation(owner_id, conversation_id):
                    conversation_id = uuid.uuid4().hex
                    self._conn.execute(
                        "INSERT INTO conversations (id, owner_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                        (conversation_id, owner_id, (question or "New chat")[:80], now, now),
                    )
                self._conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, payload_json, created_at) VALUES (?, 'user', ?, '{}', ?)",
                    (conversation_id, question, now),
                )
                cur = self._conn.execute(
                    "INSERT INTO messages (conversation_id, role, content, payload_json, created_at) VALUES (?, 'assistant', ?, ?, ?)",
                    (conversation_id, answer_payload.get("answer", ""), json.dumps(answer_payload, ensure_ascii=False), now),
                )
                self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return conversation_id, int(cur.lastrowid)

    # ---------------------------------------------------------------- feedback

    def assistant_message_owned(self, owner_id: str, message_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM messages m JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = ? AND m.role = 'assistant' AND c.owner_id = ?
                """,
                (message_id, owner_id),
            ).fetchone()
        return row is not None

    def upsert_feedback(self, owner_id: str, message_id: int, rating: str, reason: str, comment: str) -> None:
        now = _now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback (message_id, owner_id, rating, reason, comment, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET
                    rating = excluded.rating, reason = excluded.reason,
                    comment = excluded.comment, updated_at = excluded.updated_at
                """,
                (message_id, owner_id, rating, reason, scrub_free_text(comment), now, now),
            )

    def feedback_summary(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END) AS up,
                       SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END) AS down
                FROM feedback
                """
            ).fetchone()
            reasons = self._conn.execute(
                "SELECT reason, COUNT(*) AS n FROM feedback WHERE rating = 'down' GROUP BY reason ORDER BY n DESC"
            ).fetchall()
        return {
            "total": int(row["total"] or 0),
            "up": int(row["up"] or 0),
            "down": int(row["down"] or 0),
            "down_reasons": {r["reason"] or "unspecified": int(r["n"]) for r in reasons},
        }

    # ----------------------------------------------------------------- reports

    def add_report(self, owner_id: str, message_id: Optional[int], category: str, description: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO reports (message_id, owner_id, category, description, created_at) VALUES (?, ?, ?, ?, ?)",
                (message_id, owner_id, category, scrub_free_text(description), _now()),
            )
            return int(cur.lastrowid)

    def list_reports(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        sql = """
            SELECT r.id, r.message_id, r.category, r.description, r.status, r.created_at,
                   m.content AS answer_excerpt
            FROM reports r LEFT JOIN messages m ON m.id = r.message_id
        """
        args: list = []
        if status:
            sql += " WHERE r.status = ?"
            args.append(status)
        sql += " ORDER BY r.id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def set_report_status(self, report_id: int, status: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE reports SET status = ? WHERE id = ?", (status, report_id))
        return cur.rowcount > 0

    def export_reports(self) -> List[Dict[str, Any]]:
        """Reports without owner identifiers, for review exports."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.id, r.category, r.status, r.created_at, r.message_id,
                       r.description, m.content AS answer_excerpt
                FROM reports r LEFT JOIN messages m ON m.id = r.message_id ORDER BY r.id
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # --------------------------------------------------- privacy & retention

    def delete_owner_data(self, owner_id: str) -> Dict[str, int]:
        """Erase everything tied to one identity (conversations, messages, feedback, reports)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Feedback and reports first, so their counts are exact (conversations cascade to messages).
                feedback = self._conn.execute("DELETE FROM feedback WHERE owner_id = ?", (owner_id,)).rowcount
                reports = self._conn.execute("DELETE FROM reports WHERE owner_id = ?", (owner_id,)).rowcount
                convs = self._conn.execute("DELETE FROM conversations WHERE owner_id = ?", (owner_id,)).rowcount
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {"conversations": convs, "feedback": feedback, "reports": reports}

    def purge_older_than(self, days: int) -> Dict[str, int]:
        """Delete conversations not updated for `days` days, and closed reports (resolved or dismissed) older than that."""
        if days <= 0:
            return {"conversations": 0, "reports": 0}
        cutoff = (_now_dt() - timedelta(days=days)).isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                convs = self._conn.execute("DELETE FROM conversations WHERE updated_at < ?", (cutoff,)).rowcount
                reports = self._conn.execute(
                    "DELETE FROM reports WHERE created_at < ? AND status IN ('resolved', 'dismissed')", (cutoff,)
                ).rowcount
                self._conn.execute("DELETE FROM rate_limits WHERE window_start < ?", (int(_now_dt().timestamp()) - 3600,))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {"conversations": convs, "reports": reports}

    # ------------------------------------------------------------- rate limits

    def hit_rate_limit(self, bucket: str, limit: int, window_seconds: int = 60) -> bool:
        """Count one request in a fixed window. Returns False once `limit` is exceeded. Shared across processes."""
        window = int(_now_dt().timestamp()) // window_seconds * window_seconds
        with self._lock:
            row = self._conn.execute(
                """
                INSERT INTO rate_limits (bucket, window_start, hits) VALUES (?, ?, 1)
                ON CONFLICT(bucket, window_start) DO UPDATE SET hits = hits + 1
                RETURNING hits
                """,
                (bucket, window),
            ).fetchone()
        return int(row["hits"]) <= limit

    # ------------------------------------------------------------------ backup

    def backup_to(self, destination: Path) -> None:
        """Consistent online backup using SQLite's backup API (safe while the app is running)."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(str(destination))
            try:
                self._conn.backup(target)
            finally:
                target.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
