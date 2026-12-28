"""Keeping the knowledge base current: incremental index build, change detection, hot reload, feed."""

import hashlib
import json
import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import build_vector_db as builder
import pipeline.rag_pipeline as rag_module
from backend import main as backend_main
from backend.index_watcher import IndexWatcher
from backend.state import container
from config import settings
from guardrails.service import GuardrailManager
from identity_helpers import identity_headers
from ingestion import refresh
from pipeline.rag_pipeline import RAGPipeline


class FakeEmbeddingService:
    """Deterministic 8-dim vectors; records what it was asked to embed."""

    encoded: list = []

    def __init__(self, batch_size=32, **_):
        self.model_name = "fake/embedder"
        self.device = "cpu"

    @property
    def dimension(self):
        return 8

    def encode(self, texts, show_progress_bar=False):
        FakeEmbeddingService.encoded.extend(texts)
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, hash(t) % 8] = 1.0
        return out


def _chunk(i: int, text: str) -> dict:
    return {"id": i, "text": text, "source": f"doc{i}.pdf", "url": f"https://nitkkr.ac.in/doc{i}.pdf", "header": f"Doc {i}"}


@pytest.fixture
def index_paths(tmp_path, monkeypatch):
    paths = {
        "CHUNKS_PATH": tmp_path / "all_chunks.json",
        "FAISS_INDEX_PATH": tmp_path / "vector_db" / "faiss_index.bin",
        "METADATA_PATH": tmp_path / "vector_db" / "metadata.pkl",
        "INDEX_INFO_PATH": tmp_path / "vector_db" / "index_info.json",
        "VECTOR_DB_DIR": tmp_path / "vector_db",
    }
    for name, value in paths.items():
        monkeypatch.setattr(builder, name, value)
    monkeypatch.setattr("retrieval.embeddings.EmbeddingService", FakeEmbeddingService)
    FakeEmbeddingService.encoded = []
    return paths


def test_incremental_build_embeds_only_new_or_changed_chunks(index_paths):
    chunks = [_chunk(1, "Hostel fee is Rs 62,500."), _chunk(2, "Attendance must be 75%.")]
    index_paths["CHUNKS_PATH"].write_text(json.dumps(chunks), encoding="utf-8")
    first = builder.build_vector_database()
    assert first == {"vectors": 2, "reused": 0, "embedded": 2, "documents": 2}

    # A new upload adds one chunk and one existing chunk is edited.
    chunks.append(_chunk(3, "New circular: exams postponed to 5 December."))
    chunks[1]["text"] = "Attendance must be 75% in each course."
    index_paths["CHUNKS_PATH"].write_text(json.dumps(chunks), encoding="utf-8")
    FakeEmbeddingService.encoded = []
    second = builder.build_vector_database()
    assert second["reused"] == 1 and second["embedded"] == 2
    assert len(FakeEmbeddingService.encoded) == 2

    manifest = json.loads(index_paths["INDEX_INFO_PATH"].read_text(encoding="utf-8"))
    assert manifest["embedding_model"] == "fake/embedder" and manifest["vectors"] == 3
    assert not list(index_paths["VECTOR_DB_DIR"].glob("*.tmp"))  # atomic writes leave no temp files


def test_full_flag_reembeds_everything(index_paths):
    index_paths["CHUNKS_PATH"].write_text(json.dumps([_chunk(1, "Library opens at 9 AM.")]), encoding="utf-8")
    builder.build_vector_database()
    FakeEmbeddingService.encoded = []
    stats = builder.build_vector_database(full=True)
    assert stats["embedded"] == 1 and stats["reused"] == 0


# ------------------------------------------------------------- change detection

def test_change_detection_and_updates_feed(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "UPDATES_PATH", tmp_path / "updates.json")
    assert not refresh.has_changes({"new_files": [], "changed_files": [], "new_pages": [], "changed_pages": []})
    changes = {
        "new_files": [{"url": "https://nitkkr.ac.in/cal-2026.pdf", "title": "Academic Calendar 2026-27"}],
        "changed_files": [{"url": "https://nitkkr.ac.in/fee.pdf", "title": "Fee Structure"}],
        "new_pages": [], "changed_pages": [],
    }
    assert refresh.has_changes(changes)
    assert refresh.publish_updates(changes, "2026-12-05T00:00:00+00:00") == 2
    assert refresh.publish_updates(changes, "2026-12-06T00:00:00+00:00") == 0  # no duplicates on re-run
    feed = json.loads((tmp_path / "updates.json").read_text(encoding="utf-8"))
    assert feed[0]["kind"] == "new" and feed[0]["title"] == "Academic Calendar 2026-27"


def test_refresh_lock_prevents_concurrent_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "REFRESH_LOCK_PATH", tmp_path / "refresh.lock")
    with refresh.RefreshLock():
        with pytest.raises(SystemExit):
            with refresh.RefreshLock():
                pass
    assert not (tmp_path / "refresh.lock").exists()


def test_refresh_skips_rebuild_when_crawl_found_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(refresh, "REFRESH_LOCK_PATH", tmp_path / "refresh.lock")
    monkeypatch.setattr(refresh, "PENDING_CHANGES_PATH", tmp_path / "pending_changes.json")
    stages = []
    monkeypatch.setattr(refresh, "_run", lambda label, cmd: stages.append(label))
    monkeypatch.setattr(refresh, "read_crawl_changes", lambda path: {"new_files": [], "changed_files": []})
    result = refresh.refresh_once(crawl=True)
    assert stages == ["crawl"] and result["rebuilt"] is False


def test_failed_build_is_retried_even_when_the_next_crawl_finds_nothing(tmp_path, monkeypatch):
    import config

    pending = tmp_path / "pending_changes.json"
    crawl_changes = tmp_path / refresh.CRAWL_CHANGES_FILE
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(refresh, "REFRESH_LOCK_PATH", tmp_path / "refresh.lock")
    monkeypatch.setattr(refresh, "PENDING_CHANGES_PATH", pending)
    monkeypatch.setattr(refresh, "UPDATES_PATH", tmp_path / "updates.json")
    monkeypatch.setattr(refresh, "_pending_ocr_pages", lambda: 0)
    stages, fail_on = [], {"stage": "index"}

    def run(label, cmd):
        stages.append(label)
        if label == fail_on["stage"]:
            raise RuntimeError("stage failed")

    monkeypatch.setattr(refresh, "_run", run)
    new_file = {"url": "https://nitkkr.ac.in/cal-2026.pdf", "title": "Academic Calendar 2026-27"}
    crawl_changes.write_text(json.dumps({"new_files": [new_file]}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        refresh.refresh_once(crawl=True)
    assert json.loads(pending.read_text(encoding="utf-8"))["new_files"] == [new_file]

    # The crawler already stored the new hash, so the next crawl reports no change at all.
    crawl_changes.write_text(json.dumps({"new_files": []}), encoding="utf-8")
    fail_on["stage"] = ""
    stages.clear()
    result = refresh.refresh_once(crawl=True)
    assert result["rebuilt"] is True and result["published_updates"] == 1 and "index" in stages
    assert not pending.exists()

    stages.clear()
    assert refresh.refresh_once(crawl=True)["rebuilt"] is False and stages == ["crawl"]


# ------------------------------------------------------ crawler: file change detection

FEE_URL = "https://nitkkr.ac.in/wp-content/uploads/fee.pdf"


class _FakeResponse:
    def __init__(self, status: int, body: bytes = b"", headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def iter_content(self, chunk_size=65536):
        yield self._body


class _FakeSession:
    def __init__(self, response):
        self.response, self.sent_headers = response, []

    def get(self, url, headers=None, **_):
        self.sent_headers.append(headers)
        return self.response


@pytest.fixture
def make_crawler(tmp_path, monkeypatch):
    """A crawler with no network access whose folders and metadata live in tmp_path."""
    from ingestion import website_crawler as wc

    monkeypatch.setattr(wc, "FILE_URLS_PATH", tmp_path / "file_urls.json")
    monkeypatch.setattr(wc, "HTML_PAGES_PATH", tmp_path / "html_pages.json")
    for attr in ("PDF_FOLDER", "HTML_FOLDER", "HTML_RAW_FOLDER", "EXCEL_FOLDER", "PROCESSED_DIR"):
        monkeypatch.setattr(wc.CrawlerConfig, attr, tmp_path / attr.lower())
    monkeypatch.setattr(wc.WebCrawler, "_load_robots", lambda self: None)
    pdfs = tmp_path / "pdf_folder"

    def make(previous_records, response, local_copy: bytes = None):
        (tmp_path / "file_urls.json").write_text(json.dumps(previous_records), encoding="utf-8")
        crawler = wc.WebCrawler(wc.CrawlerConfig(delay=0))
        if local_copy is not None:
            (pdfs / "fee.pdf").write_bytes(local_copy)
        crawler.session = _FakeSession(response)
        return crawler

    return make, pdfs


def test_identical_redownload_is_not_a_change(make_crawler):
    make, pdfs = make_crawler
    # A record from the old crawler has no validators, so the server sends the whole file again.
    crawler = make([{"filename": "fee.pdf", "url": FEE_URL, "type": "pdf"}],
                   _FakeResponse(200, b"%PDF fee v1", {"ETag": '"e1"'}), local_copy=b"%PDF fee v1")
    crawler.download_file(FEE_URL, pdfs, "pdf")
    assert crawler.changes["changed_files"] == [] and crawler.stats["unchanged"] == 1
    record = crawler.downloaded_files[0]
    assert record.sha1 == hashlib.sha1(b"%PDF fee v1").hexdigest() and record.etag == '"e1"'


def test_missing_local_copy_with_same_content_is_restored_quietly(make_crawler):
    make, pdfs = make_crawler
    known = {"filename": "fee.pdf", "url": FEE_URL, "type": "pdf", "etag": '"e1"',
             "sha1": hashlib.sha1(b"%PDF fee v1").hexdigest()}
    crawler = make([known], _FakeResponse(200, b"%PDF fee v1"))  # e.g. a new server without data/
    crawler.download_file(FEE_URL, pdfs, "pdf")
    assert crawler.session.sent_headers == [{}]  # nothing local to validate against
    assert crawler.changes["changed_files"] == [] and (pdfs / "fee.pdf").read_bytes() == b"%PDF fee v1"


def test_changed_and_new_files_are_reported(make_crawler):
    make, pdfs = make_crawler
    crawler = make([{"filename": "fee.pdf", "url": FEE_URL, "type": "pdf", "etag": '"e1"'}],
                   _FakeResponse(200, b"%PDF fee v2"), local_copy=b"%PDF fee v1")
    crawler.download_file(FEE_URL, pdfs, "pdf")
    crawler.download_file(FEE_URL.replace("fee", "calendar"), pdfs, "pdf")
    assert crawler.session.sent_headers[0] == {"If-None-Match": '"e1"'}
    assert [c["url"] for c in crawler.changes["changed_files"]] == [FEE_URL]
    assert [c["filename"] for c in crawler.changes["new_files"]] == ["calendar.pdf"]


def test_not_modified_keeps_the_known_hash(make_crawler):
    make, pdfs = make_crawler
    crawler = make([{"filename": "fee.pdf", "url": FEE_URL, "type": "pdf", "etag": '"e1"', "sha1": "abc"}],
                   _FakeResponse(304), local_copy=b"%PDF fee v1")
    crawler.download_file(FEE_URL, pdfs, "pdf")
    assert crawler.downloaded_files[0].sha1 == "abc" and crawler.stats["unchanged"] == 1
    assert not crawler.changes["changed_files"] and not crawler.changes["new_files"]


# ------------------------------------------------------------------- hot reload

class _NoLLM:
    def stream_with_tools(self, *a, **k):
        yield {"type": "done", "text": ""}


@pytest.fixture
def reload_pipeline(tmp_path, monkeypatch):
    meta = tmp_path / "metadata.pkl"
    info = tmp_path / "index_info.json"
    for name, value in {
        "METADATA_PATH": meta, "INDEX_INFO_PATH": info, "FAISS_INDEX_PATH": tmp_path / "faiss_index.bin",
        "FILE_URLS_PATH": tmp_path / "none.json", "NAVIGATION_PATH": tmp_path / "none2.json",
    }.items():
        monkeypatch.setattr(rag_module, name, value)
    meta.write_bytes(pickle.dumps([_chunk(1, "old")]))
    info.write_text(json.dumps({"built_at": "2026-12-01T00:00:00+00:00"}), encoding="utf-8")
    guard = GuardrailManager(groq_client=None)
    guard._groq_client = None
    pipe = RAGPipeline(llm=_NoLLM(), guardrails=guard, load_models=False, web_search=None)
    return pipe, meta, info


def test_reload_swaps_snapshot_only_when_manifest_changes(reload_pipeline):
    pipe, meta, info = reload_pipeline
    assert pipe.index_version == "2026-12-01T00:00:00+00:00" and len(pipe.metadata) == 1
    old_toolkit = pipe.toolkit
    assert pipe.reload_knowledge_base() is False  # same version: nothing to do

    meta.write_bytes(pickle.dumps([_chunk(1, "old"), _chunk(2, "new upload")]))
    info.write_text(json.dumps({"built_at": "2026-12-05T00:00:00+00:00"}), encoding="utf-8")
    assert pipe.reload_knowledge_base() is True
    assert len(pipe.metadata) == 2 and pipe.index_version.startswith("2026-12-05")
    assert pipe.toolkit is not old_toolkit  # requests already running keep the old snapshot


def test_broken_new_index_keeps_serving_the_old_one(reload_pipeline, monkeypatch):
    pipe, meta, info = reload_pipeline
    pipe.knowledge_base_ready = True  # pretend the current index is healthy
    before = pipe.toolkit
    monkeypatch.setattr(pipe, "_build_snapshot", lambda: {
        "metadata": [], "document_urls": [], "navigation_pages": [], "ready": False,
        "version": "2026-12-09", "toolkit": object(), "error": "IndexMismatchError: dimension"})
    info.write_text(json.dumps({"built_at": "2026-12-09T00:00:00+00:00"}), encoding="utf-8")
    assert pipe.reload_knowledge_base() is False
    assert pipe.toolkit is before and pipe.knowledge_base_ready


def test_watcher_calls_reload_periodically():
    import threading

    called = threading.Event()
    watcher = IndexWatcher(lambda: called.set() or True, interval=0.05)
    watcher.start()
    assert called.wait(2.0)
    watcher.stop()


# -------------------------------------------------------------------------- API

@pytest.fixture
def api(tmp_path, monkeypatch, reload_pipeline):
    pipe, _, _ = reload_pipeline
    monkeypatch.setattr(container, "pipeline", pipe)
    monkeypatch.setattr(backend_main, "UPDATES_PATH", tmp_path / "updates.json")
    monkeypatch.setattr(settings, "admin_token", SecretStr("admin-token-0123456789abcdef0123"))
    return TestClient(backend_main.app, raise_server_exceptions=False, headers=identity_headers())


def test_updates_feed_endpoint_filters_unofficial_links(api, tmp_path):
    (tmp_path / "updates.json").write_text(json.dumps([
        {"title": "Calendar 2026", "url": "https://nitkkr.ac.in/cal.pdf", "kind": "new", "detected_at": "2026-12-05"},
        {"title": "Injected", "url": "https://evil.example.com/x.pdf", "kind": "new", "detected_at": "2026-12-05"},
    ]), encoding="utf-8")
    updates = api.get("/api/updates").json()["updates"]
    assert [u["title"] for u in updates] == ["Calendar 2026"]


def test_health_reports_last_updated(api):
    assert api.get("/health").json()["last_updated"] == "2026-12-01T00:00:00+00:00"


def test_admin_reload_requires_token(api):
    assert api.post("/api/admin/reload-index").status_code == 403
    ok = api.post("/api/admin/reload-index", headers={"X-Admin-Token": "admin-token-0123456789abcdef0123"})
    assert ok.status_code == 200 and "reloaded" in ok.json()
