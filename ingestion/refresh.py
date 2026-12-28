"""
Keep the knowledge base in step with the official website.

One refresh:
  1. Incremental crawl (conditional GETs: unchanged files are not downloaded again).
  2. If nothing changed -> stop. This is the common case and costs a few minutes of polite crawling.
  3. Otherwise: extract (per-file cache, so only new files are parsed) -> OCR newly queued scanned
     pages -> chunk -> incremental index build (only new/changed chunks are embedded).
  4. Publish new documents to the "What's new" feed (processed/updates.json).

The crawler records new file hashes before the index is built, so a failure in step 3 would make the
next crawl report "nothing changed". Detected changes are therefore kept in
processed/pending_changes.json until a build succeeds.

The running backend notices the new index manifest and hot-swaps it; no restart is needed.
Questions asking for the "latest" information also search the live website at answer time, which
covers uploads made between two refreshes.

    py -3.12 -m ingestion.refresh                          # one refresh now
    py -3.12 -m ingestion.refresh --loop --interval-hours 6
    py -3.12 -m ingestion.refresh --skip-crawl --force     # rebuild from files already on disk
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List

from config import PENDING_CHANGES_PATH, REFRESH_LOCK_PATH, UPDATES_PATH
from ingest import _pending_ocr_pages, _python, _run

CRAWL_CHANGES_FILE = "crawl_changes.json"
CHANGE_KEYS = ("new_files", "changed_files", "new_pages", "changed_pages")
STALE_LOCK_SECONDS = 6 * 3600
MAX_UPDATES = 100


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RefreshLock:
    """Single-run lock: a second refresh exits instead of corrupting files mid-build."""

    def __enter__(self):
        REFRESH_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        if REFRESH_LOCK_PATH.exists() and time.time() - REFRESH_LOCK_PATH.stat().st_mtime > STALE_LOCK_SECONDS:
            REFRESH_LOCK_PATH.unlink(missing_ok=True)  # left behind by a crashed run
        try:
            fd = os.open(str(REFRESH_LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit("Another refresh is already running (processed/refresh.lock). Exiting.")
        os.write(fd, f"{os.getpid()} {_now()}".encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        REFRESH_LOCK_PATH.unlink(missing_ok=True)
        return False


def read_crawl_changes(path) -> Dict[str, List[Dict[str, str]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, list)}


def has_changes(changes: Dict[str, List]) -> bool:
    return any(changes.get(k) for k in CHANGE_KEYS)


def merge_changes(pending: Dict[str, List], found: Dict[str, List]) -> Dict[str, List]:
    """Changes left over from a failed refresh plus the ones just found, one entry per URL and kind."""
    merged: Dict[str, List] = {}
    for key in CHANGE_KEYS:
        by_url = {}
        for item in [*pending.get(key, []), *found.get(key, [])]:
            by_url[item.get("url") if isinstance(item, dict) else item] = item
        merged[key] = list(by_url.values())
    return merged


def save_pending_changes(changes: Dict[str, List]) -> None:
    PENDING_CHANGES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PENDING_CHANGES_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(changes, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PENDING_CHANGES_PATH)


def publish_updates(changes: Dict[str, List[Dict[str, str]]], detected_at: str) -> int:
    """Prepend newly added/updated documents to the feed shown to users. Returns entries added."""
    try:
        feed = json.loads(UPDATES_PATH.read_text(encoding="utf-8")) if UPDATES_PATH.exists() else []
    except (OSError, json.JSONDecodeError):
        feed = []
    known = {(item.get("url"), item.get("kind")) for item in feed}
    fresh = []
    for kind, key in (("new", "new_files"), ("updated", "changed_files")):
        for item in changes.get(key, []):
            url = item.get("url", "")
            if url and (url, kind) not in known:
                fresh.append({"title": item.get("title") or item.get("filename") or url, "url": url,
                              "kind": kind, "detected_at": detected_at})
    if fresh:
        tmp = UPDATES_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps((fresh + feed)[:MAX_UPDATES], indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, UPDATES_PATH)
    return len(fresh)


def refresh_once(crawl: bool = True, max_pages: int = 500, force: bool = False, skip_ocr: bool = False) -> Dict:
    from config import PROCESSED_DIR

    ingest_py, gpu_py = _python("INGEST_PYTHON"), _python("GPU_PYTHON")
    started = _now()
    with RefreshLock():
        if crawl:
            _run("crawl", gpu_py + ["-m", "ingestion.website_crawler", "--max-pages", str(max_pages)])
        changes = merge_changes(
            read_crawl_changes(PENDING_CHANGES_PATH),
            read_crawl_changes(PROCESSED_DIR / CRAWL_CHANGES_FILE) if crawl else {},
        )
        if not force and not has_changes(changes):
            print("No new or changed documents on the website; index is up to date.")
            return {"started_at": started, "rebuilt": False, "changes": {k: len(v) for k, v in changes.items()}}

        if has_changes(changes):
            save_pending_changes(changes)  # cleared below, only after the new index is in place
        _run("extract", ingest_py + ["-W", "ignore", "-m", "ingestion.extract_data"])
        if not skip_ocr and _pending_ocr_pages():
            _run("ocr", gpu_py + ["-W", "ignore", "-m", "ingestion.ocr_pages"])
            _run("extract (merge OCR)", ingest_py + ["-W", "ignore", "-m", "ingestion.extract_data"])
        _run("chunk", gpu_py + ["-W", "ignore", "-m", "ingestion.chunk_data"])
        _run("index", gpu_py + ["-W", "ignore", "build_vector_db.py"])
        added = publish_updates(changes, _now())
        PENDING_CHANGES_PATH.unlink(missing_ok=True)
    summary = {"started_at": started, "rebuilt": True, "published_updates": added,
               "changes": {k: len(v) for k, v in changes.items()}}
    print(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-crawl", action="store_true", help="Use files already on disk.")
    parser.add_argument("--force", action="store_true", help="Rebuild even when the crawl found no changes.")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--max-pages", type=int, default=500)
    parser.add_argument("--loop", action="store_true", help="Keep running, one refresh per interval.")
    parser.add_argument("--interval-hours", type=float, default=6.0)
    args = parser.parse_args()

    while True:
        try:
            refresh_once(crawl=not args.skip_crawl, max_pages=args.max_pages, force=args.force, skip_ocr=args.skip_ocr)
        except SystemExit as exc:
            print(exc, file=sys.stderr)
            if not args.loop:
                raise
        except Exception as exc:  # keep the scheduler alive; the next run retries
            print(f"Refresh failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if not args.loop:
                raise
        if not args.loop:
            return
        time.sleep(max(60.0, args.interval_hours * 3600))


if __name__ == "__main__":
    main()
