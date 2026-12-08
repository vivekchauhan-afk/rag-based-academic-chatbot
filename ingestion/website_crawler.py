"""
Polite, incremental crawler for the official NIT Kurukshetra website.

* Respects robots.txt and waits between requests.
* Saves each page's *main content* (menus/headers/footers removed) to `data/html/*.txt` and the
  raw HTML to `data/html_raw/` for future re-extraction.
* Records Last-Modified / ETag so documents get dates and re-crawls only download changed files
  (conditional GET -> HTTP 304 skips the download).
* Records each file's SHA-1, so a file the server sends again with identical bytes is not treated
  as changed (not re-indexed, not announced as "updated").
* Keeps the anchor text that linked to each PDF as its human-readable title.

    py -3.12 -m ingestion.website_crawler [--max-pages 500] [--delay 0.5]
"""

import argparse
import hashlib
import json
import re
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set
from urllib import robotparser
from urllib.parse import unquote, urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
import urllib3
from bs4 import BeautifulSoup

from config import (
    DATA_DIR,
    EXCEL_DIR,
    FILE_URLS_PATH,
    HTML_DIR,
    HTML_PAGES_PATH,
    PDF_DIR,
    PROCESSED_DIR,
    settings,
)
from schemas.documents import CrawledFileRecord, HtmlPageRecord, NavigationItem

USER_AGENT = "NITK-AcademicAssistant-Crawler/2.0"
HTML_RAW_DIR = DATA_DIR / "html_raw"
# What changed in the last crawl; read by ingestion/refresh.py to decide whether to rebuild.
CRAWL_CHANGES_PATH = PROCESSED_DIR / "crawl_changes.json"


def _sha1_of(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CrawlerConfig:
    """Configuration for website crawling."""

    BASE_URL: str = settings.college_website
    BASE_DIR: Path = DATA_DIR
    PDF_FOLDER: Path = PDF_DIR
    HTML_FOLDER: Path = HTML_DIR
    HTML_RAW_FOLDER: Path = HTML_RAW_DIR
    EXCEL_FOLDER: Path = EXCEL_DIR
    PROCESSED_DIR: Path = PROCESSED_DIR

    MAX_PAGES: int = 500
    # Pages students depend on most. They are crawled first on every run, on top of the MAX_PAGES
    # breadth-first budget: a breadth-first crawl from the home page alone never reaches them, which
    # left the regulations, fee structures and current academic calendars out of the index.
    PRIORITY_PATHS = (
        "/academic-calender/",
        "/program-b-tech-m-tech-regulations/",
        "/fee-structure/",
        "/handbook-of-information-2025-26/",
        "/hostels-3/",
        "/hostel-charges-mess-electricity-etc-and-payment-instructions-for-students-of-2025-batch/",
        "/scheme/",
        "/ug-pg-phd-ordinances/",
    )
    REQUEST_TIMEOUT: int = 20
    REQUEST_DELAY: float = 0.5
    VERIFY_SSL: bool = True

    VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".wmv", ".mkv", ".webm")
    SKIP_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".zip", ".rar", ".doc", ".docx", ".ppt", ".pptx")
    PDF_EXTENSIONS = (".pdf",)
    EXCEL_EXTENSIONS = (".xls", ".xlsx")

    # Files that hold student-level records (results, roll sheets, merit lists, mark sheets) are never
    # downloaded: the index must not contain names with roll numbers and grades, and the ingestion-time
    # privacy scrubber is a heuristic second line of defence, not the first.
    PRIVATE_FILE_RE = re.compile(
        r"(?i)result|roll[-_ ]?(?:sheet|list|no)|merit[-_ ]?list|marks?[-_ ]?(?:sheet|list|statement)|"
        r"grade[-_ ]?(?:sheet|card)|award[-_ ]?list|attendance[-_ ]?(?:sheet|list)|provisional[-_ ]?roll|"
        r"defaulter|detained[-_ ]?list|fee[-_ ]?(?:due|pending)[-_ ]?list"
    )
    DOWNLOAD_FILES: bool = True
    CHECKPOINT_EVERY: int = 50

    def __init__(self, max_pages: int = 500, verify_ssl: bool = True, delay: float = 0.5, download_files: bool = True):
        self.MAX_PAGES = max_pages
        self.VERIFY_SSL = verify_ssl
        self.REQUEST_DELAY = delay
        self.DOWNLOAD_FILES = download_files
        for folder in (self.PDF_FOLDER, self.HTML_FOLDER, self.HTML_RAW_FOLDER, self.EXCEL_FOLDER, self.PROCESSED_DIR):
            folder.mkdir(parents=True, exist_ok=True)


# Backward-compatible alias
Config = CrawlerConfig


class WebCrawler:
    """Breadth-first institutional website crawler saving main-content text, files, and navigation."""

    def __init__(self, config: CrawlerConfig):
        self.config = config
        if not config.VERIFY_SSL:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self.session = self._create_session()
        self.visited: Set[str] = set()
        self.priority_urls: List[str] = [
            self.normalize_url(urljoin(config.BASE_URL, path)) for path in config.PRIORITY_PATHS
        ]
        start = list(dict.fromkeys(self.priority_urls + [config.BASE_URL]))
        self.enqueued: Set[str] = set(start)
        self.queue: deque = deque(start)
        self.robots = self._load_robots()

        self.previous_files: Dict[str, Dict] = self._load_previous_files()
        self.previous_page_hashes: Dict[str, str] = self._load_previous_page_hashes()
        self.changes: Dict[str, List[Dict[str, str]]] = {
            "new_files": [], "changed_files": [], "new_pages": [], "changed_pages": [],
        }
        self.downloaded_urls: Set[str] = set()
        self.saved_filenames: Set[str] = {r["filename"] for r in self.previous_files.values() if r.get("filename")}
        self.downloaded_files: List[CrawledFileRecord] = []
        self.anchor_titles: Dict[str, str] = {}
        self.html_pages: List[HtmlPageRecord] = []
        self.navigation: List[NavigationItem] = []
        self.visited_navigation: Set[tuple] = set()
        # Pages fetched and parsed in this run. Metadata of pages that failed (site down, network
        # outage) is carried over from the previous crawl instead of being dropped.
        self.fetched_pages: Set[str] = set()
        self.stats = {"downloaded": 0, "unchanged": 0, "failed": 0}

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        session.verify = self.config.VERIFY_SSL
        session.headers.update({"User-Agent": USER_AGENT})
        adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=3)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def _load_robots(self) -> Optional[robotparser.RobotFileParser]:
        parser = robotparser.RobotFileParser()
        try:
            resp = self.session.get(urljoin(self.config.BASE_URL, "/robots.txt"), timeout=self.config.REQUEST_TIMEOUT)
            if resp.status_code == 200:
                parser.parse(resp.text.splitlines())
                return parser
        except requests.RequestException:
            pass
        return None

    def _load_previous_files(self) -> Dict[str, Dict]:
        """Previous crawl's file records keyed by URL, enabling conditional (incremental) downloads."""
        if not FILE_URLS_PATH.exists():
            return {}
        try:
            data = json.loads(FILE_URLS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        items = data if isinstance(data, list) else [{"filename": k, "url": v} for k, v in data.items()]
        return {r["url"]: r for r in items if r.get("url")}

    @staticmethod
    def _load_previous_page_hashes() -> Dict[str, str]:
        if not HTML_PAGES_PATH.exists():
            return {}
        try:
            return {r["url"]: r.get("content_hash", "") for r in json.loads(HTML_PAGES_PATH.read_text(encoding="utf-8")) if r.get("url")}
        except (OSError, json.JSONDecodeError, TypeError):
            return {}

    def allowed(self, url: str) -> bool:
        return self.robots is None or self.robots.can_fetch(USER_AGENT, url)

    def is_internal_link(self, link: str) -> bool:
        base_domain = urlparse(self.config.BASE_URL).netloc.lower()
        link_domain = urlparse(link).netloc.lower()
        return link_domain == "" or link_domain == base_domain or link_domain.endswith("." + base_domain)

    @staticmethod
    def clean_filename(url: str) -> str:
        """Build a collision-safe filename from URL path and optional query string."""
        parsed = urlparse(url)
        path = unquote(parsed.path.strip("/")) or "index"
        safe_path = "".join(c if c.isalnum() or c in "-_." else "_" for c in path.replace("/", "_"))
        if parsed.query:
            safe_path = f"{safe_path}_{hashlib.sha1(parsed.query.encode('utf-8')).hexdigest()[:8]}"
        return safe_path[:180]

    @staticmethod
    def normalize_url(url: str) -> str:
        """Remove fragment identifier and trailing slash."""
        return url.split("#")[0].rstrip("/")

    def save_html_page(self, url: str, response: requests.Response, soup: BeautifulSoup) -> str:
        """Save main-content text (+ raw HTML) and record page metadata."""
        from ingestion.extract_data import html_main_text

        base = self.clean_filename(url)
        raw_html = response.text
        (self.config.HTML_RAW_FOLDER / f"{base}.html").write_text(raw_html, encoding="utf-8")
        text = html_main_text(raw_html)
        filename = f"{base}.txt"
        (self.config.HTML_FOLDER / filename).write_text(text, encoding="utf-8")

        title = soup.title.text.strip() if soup.title and soup.title.text else ""
        content_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
        old_hash = self.previous_page_hashes.get(url)
        if old_hash is None:
            self.changes["new_pages"].append({"url": url, "title": title})
        elif old_hash != content_hash:
            self.changes["changed_pages"].append({"url": url, "title": title})
        self.html_pages.append(
            HtmlPageRecord(
                url=url,
                title=title,
                file=filename,
                last_modified=response.headers.get("Last-Modified", ""),
                etag=response.headers.get("ETag", ""),
                content_hash=content_hash,
            )
        )
        return title

    def _unique_filename(self, file_url: str, file_type: str) -> str:
        previous = self.previous_files.get(file_url)
        if previous and previous.get("filename"):
            return previous["filename"]
        raw_name = unquote(os.path.basename(urlparse(file_url).path)).strip()
        if not raw_name:
            raw_name = self.clean_filename(file_url) + (".pdf" if file_type == "pdf" else ".xlsx")
        candidate = raw_name
        if candidate in self.saved_filenames:
            stem, ext = os.path.splitext(raw_name)
            candidate = f"{stem}_{hashlib.sha1(file_url.encode('utf-8')).hexdigest()[:6]}{ext}"
        self.saved_filenames.add(candidate)
        return candidate

    def download_file(self, file_url: str, folder: Path, file_type: str, parent_url: str = "") -> None:
        """Download a PDF/Excel file and record whether its content really changed.

        A conditional GET lets the server answer 304 (unchanged) without sending the file. When it sends the
        file anyway (no validators stored, or the local copy is missing), the SHA-1 of the bytes is compared
        with the copy known from earlier crawls, so identical content is never reported as a change.
        """
        if file_url in self.downloaded_urls or not self.allowed(file_url):
            return
        if not self.config.DOWNLOAD_FILES or self.config.PRIVATE_FILE_RE.search(file_url.rsplit("/", 1)[-1]):
            return
        self.downloaded_urls.add(file_url)
        previous = self.previous_files.get(file_url, {})
        filename = self._unique_filename(file_url, file_type)
        filepath = folder / filename
        # Hash of the version we already have: stored by an earlier crawl, else computed from the local copy.
        known_sha1 = previous.get("sha1", "") or (_sha1_of(filepath) if previous and filepath.exists() else "")

        headers = {}
        if filepath.exists():
            if previous.get("etag"):
                headers["If-None-Match"] = previous["etag"]
            if previous.get("last_modified"):
                headers["If-Modified-Since"] = previous["last_modified"]

        try:
            response = self.session.get(file_url, timeout=self.config.REQUEST_TIMEOUT, stream=True, headers=headers)
            if response.status_code == 304:
                self.stats["unchanged"] += 1
                last_modified, etag = previous.get("last_modified", ""), previous.get("etag", "")
                sha1 = known_sha1
            elif response.status_code == 200:
                tmp = filepath.with_suffix(filepath.suffix + ".part")
                digest = hashlib.sha1()
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            digest.update(chunk)
                os.replace(tmp, filepath)
                sha1 = digest.hexdigest()
                last_modified, etag = response.headers.get("Last-Modified", ""), response.headers.get("ETag", "")
                if previous and sha1 == known_sha1:
                    self.stats["unchanged"] += 1  # same bytes as before: nothing to re-index or announce
                else:
                    self.stats["downloaded"] += 1
                    change = {"url": file_url,
                              "title": self.anchor_titles.get(file_url, previous.get("title", "")) or filename,
                              "filename": filename}
                    self.changes["changed_files" if previous else "new_files"].append(change)
                    print(f"Downloaded {file_type.upper()}: {filename}")
            else:
                self.stats["failed"] += 1
                print(f"Download failed ({response.status_code}): {file_url}")
                return
            time.sleep(self.config.REQUEST_DELAY)
        except requests.RequestException as exc:
            self.stats["failed"] += 1
            print(f"Download error ({file_url}): {exc}")
            return

        self.downloaded_files.append(
            CrawledFileRecord(
                filename=filename,
                url=file_url,
                type=file_type,  # type: ignore[arg-type]
                title=self.anchor_titles.get(file_url) or previous.get("title") or "",
                last_modified=last_modified,
                etag=etag,
                parent_url=parent_url,
                sha1=sha1,
            )
        )

    def process_link(self, link, current_url: str, current_title: str) -> None:
        """Inspect an anchor tag, record navigation metadata, and enqueue internal links."""
        href = link.get("href")
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "whatsapp:")):
            return
        link_text = link.get_text(" ", strip=True)
        full_url = self.normalize_url(urljoin(current_url, href))
        lower_url = full_url.lower()
        if lower_url.endswith(self.config.VIDEO_EXTENSIONS + self.config.SKIP_EXTENSIONS):
            return

        internal = self.is_internal_link(full_url)
        if link_text and len(link_text) > 2 and internal:
            nav_key = (lower_url, link_text.lower())
            if nav_key not in self.visited_navigation:
                self.visited_navigation.add(nav_key)
                self.navigation.append(
                    NavigationItem(parent_title=current_title, parent_url=current_url, title=link_text, url=full_url, type="page")
                )

        if lower_url.endswith(self.config.PDF_EXTENSIONS + self.config.EXCEL_EXTENSIONS):
            if link_text and len(link_text) > 3 and full_url not in self.anchor_titles:
                self.anchor_titles[full_url] = link_text[:160]
            if internal:
                is_pdf = lower_url.endswith(self.config.PDF_EXTENSIONS)
                self.download_file(
                    full_url,
                    self.config.PDF_FOLDER if is_pdf else self.config.EXCEL_FOLDER,
                    "pdf" if is_pdf else "excel",
                    parent_url=current_url,
                )
            return

        if internal and full_url not in self.enqueued and self.allowed(full_url):
            self.enqueued.add(full_url)
            self.queue.append(full_url)

    def crawl_page(self, url: str) -> None:
        """Fetch a single URL and process HTML or a direct file response."""
        try:
            response = self.session.get(url, timeout=self.config.REQUEST_TIMEOUT)
            if response.status_code != 200:
                print(f"Status {response.status_code}: {url}")
                return
            content_type = response.headers.get("Content-Type", "").lower()
            if "application/pdf" in content_type:
                self.download_file(url, self.config.PDF_FOLDER, "pdf")
                return
            if content_type and "text/html" not in content_type:
                return

            soup = BeautifulSoup(response.text, "html.parser")
            current_title = self.save_html_page(url, response, soup)
            self.fetched_pages.add(url)
            for link in soup.select("a[href]"):
                self.process_link(link, url, current_title)
            time.sleep(self.config.REQUEST_DELAY)
        except requests.RequestException as exc:
            print(f"Error crawling {url}: {exc}")

    def crawl(self) -> None:
        """Execute BFS crawling up to `MAX_PAGES`."""
        print(f"Starting crawler on {self.config.BASE_URL} (robots.txt {'loaded' if self.robots else 'not found'})")
        budget = self.config.MAX_PAGES + len(self.priority_urls)
        while self.queue and len(self.visited) < budget:
            current_url = self.queue.popleft()
            if current_url in self.visited:
                continue
            self.visited.add(current_url)
            print(f"[{len(self.visited)}/{budget}] Crawling: {current_url}")
            self.crawl_page(current_url)
            if len(self.visited) % self.config.CHECKPOINT_EVERY == 0:
                # A killed or crashed crawl keeps what it fetched (save_metadata is idempotent).
                self.save_metadata()
        print(
            f"Crawling completed. Visited {len(self.visited)} pages | files downloaded {self.stats['downloaded']}, "
            f"unchanged {self.stats['unchanged']}, failed {self.stats['failed']}."
        )

    def _carry_over(self, path: Path, model, records: list, page_key: str) -> None:
        """Keep previous records of pages not fetched in this run, so an outage cannot erase them."""
        if not path.exists():
            return
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        current = {self.normalize_url(getattr(r, page_key, "") or "") for r in records}
        kept = 0
        for row in previous if isinstance(previous, list) else []:
            page = self.normalize_url(str(row.get(page_key) or ""))
            if not page or page in self.fetched_pages or page in current:
                continue
            try:
                records.append(model.model_validate(row))
                kept += 1
            except Exception:
                continue
        if kept:
            print(f"Kept {kept} earlier {path.name} entries for pages not fetched in this run.")

    def save_metadata(self) -> None:
        """Persist file, page and navigation metadata; keep previously known files not seen this run."""
        seen = {r.url for r in self.downloaded_files}
        for url, record in self.previous_files.items():
            if url not in seen:
                try:
                    self.downloaded_files.append(CrawledFileRecord.model_validate(record))
                except Exception:
                    continue
        self._carry_over(self.config.PROCESSED_DIR / "html_pages.json", HtmlPageRecord, self.html_pages, "url")
        self._carry_over(self.config.PROCESSED_DIR / "navigation.json", NavigationItem, self.navigation, "parent_url")
        self.navigation.sort(key=lambda item: (item.parent_title, item.title))
        payloads: Dict[str, List[dict]] = {
            "file_urls.json": [r.model_dump() for r in self.downloaded_files],
            "html_pages.json": [r.model_dump() for r in self.html_pages],
            "navigation.json": [r.model_dump() for r in self.navigation],
        }
        for filename, data in payloads.items():
            (self.config.PROCESSED_DIR / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved {len(data)} entries to {filename}")
        summary = {
            "crawled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pages_visited": len(self.visited),
            **self.changes,
        }
        CRAWL_CHANGES_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            "Changes: "
            + ", ".join(f"{k}={len(v)}" for k, v in self.changes.items())
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl official NIT Kurukshetra pages & PDFs.")
    parser.add_argument("--max-pages", type=int, default=500, help="Maximum HTML pages to crawl.")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds to wait between requests.")
    parser.add_argument("--insecure", action="store_true", help="Disable TLS verification if the campus cert chain fails locally.")
    parser.add_argument("--html-only", action="store_true",
                        help="Fetch pages only; keep the known file list but download no PDFs/spreadsheets.")
    args = parser.parse_args()

    crawler = WebCrawler(CrawlerConfig(max_pages=args.max_pages, verify_ssl=not args.insecure, delay=args.delay,
                                       download_files=not args.html_only))
    try:
        crawler.crawl()
    except KeyboardInterrupt:
        print("\nCrawling interrupted by user; saving collected metadata...")
    finally:
        crawler.save_metadata()


if __name__ == "__main__":
    main()
