"""
Extract clean, ordered page text + markdown tables from crawled PDFs and HTML pages.

Pipeline (per PDF page):
  1. PyMuPDF text blocks in reading order (two-column aware), with table regions removed.
  2. Tables via PyMuPDF `find_tables()` -> compact markdown with a merged header row.
  3. Repeating headers/footers and page-number lines removed per document.
  4. Pages without a usable text layer (scans) or with a garbage OCR layer are queued for
     GPU OCR (`ingestion/ocr_pages.py`); cached OCR text is merged on the next run.
  5. Garbled lines dropped, student-level personal records scrubbed, and document title /
     category / date inferred.

Per-PDF extraction is cached by content hash in `processed/extract_cache/`, so re-runs only
process new or changed files.

Run with an interpreter where PyMuPDF loads (see README):
    py -3.10 -m ingestion.extract_data [--force] [--workers 12]
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

from bs4 import BeautifulSoup

from config import (
    EXTRACT_CACHE_DIR,
    EXTRACTED_DIR,
    EXTRACTED_RAW_PATH,
    FILE_URLS_PATH,
    HTML_DIR,
    HTML_PAGES_PATH,
    NAVIGATION_PATH,
    OCR_CACHE_DIR,
    OCR_QUEUE_PATH,
    PDF_DIR,
    PRIVACY_REPORT_PATH,
    PROCESSED_DIR,
    VOCABULARY_PATH,
)
from ingestion.doc_metadata import infer_metadata
from ingestion.privacy import scrub_student_records
from ingestion.text_quality import (
    MIN_TEXT_CHARS,
    REOCR_QUALITY_THRESHOLD,
    build_vocabulary,
    drop_garbled_lines,
    real_word_ratio,
)
from schemas.documents import ExtractedPage

EXTRACTOR_VERSION = "2.3"

_GENERIC_ANCHORS = {
    "click here", "here", "download", "view", "pdf", "read more", "link", "open", "more",
    "details", "view details", "download pdf", "click", "new",
}
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:[-–—(]?\s*\d{1,4}\s*[-–—)]?|page\s*\d+\s*(?:of\s*\d+)?|\d+\s*/\s*\d+)\s*$", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes while preserving paragraph boundaries."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("­", "")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _best_anchor_title(candidates: Sequence[str]) -> str:
    good = [
        c.strip() for c in candidates
        if c and c.strip().lower() not in _GENERIC_ANCHORS and 4 <= len(c.strip()) <= 160
    ]
    if not good:
        return ""
    counts = Counter(good)
    return max(counts, key=lambda t: (counts[t], len(t)))


def load_url_mappings() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str], Dict[str, str], Dict[str, str]]:
    """
    Return `(pdf_urls, html_urls, pdf_titles, html_titles, last_modified)` keyed by filename.

    PDF titles come from the anchor text that linked to the file (e.g. "Academic Calendar
    2024-25"), which is far more descriptive than the uploaded filename.
    """
    pdf_urls: Dict[str, str] = {}
    html_urls: Dict[str, str] = {}
    anchor_titles: Dict[str, List[str]] = defaultdict(list)
    html_titles: Dict[str, str] = {}
    last_modified: Dict[str, str] = {}

    if FILE_URLS_PATH.exists():
        data = json.loads(FILE_URLS_PATH.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [{"filename": k, "url": v} for k, v in data.items()]
        for item in items:
            fn, url = item.get("filename", ""), item.get("url", "")
            if fn and url:
                pdf_urls[fn] = url
                if item.get("title"):
                    anchor_titles[fn].append(item["title"])
                if item.get("last_modified"):
                    last_modified[fn] = item["last_modified"]

    if NAVIGATION_PATH.exists():
        for item in json.loads(NAVIGATION_PATH.read_text(encoding="utf-8")):
            url = item.get("url", "")
            if not url:
                continue
            path = urlparse(url).path
            if path.lower().endswith(".pdf"):
                fn = unquote(os.path.basename(path))
                if fn:
                    pdf_urls.setdefault(fn, url)
                    if item.get("title"):
                        anchor_titles[fn].append(item["title"])

    if HTML_PAGES_PATH.exists():
        for item in json.loads(HTML_PAGES_PATH.read_text(encoding="utf-8")):
            fn, url = item.get("file", ""), item.get("url", "")
            if fn and url and fn not in html_urls:
                html_urls[fn] = url
                title = re.sub(r"\s*[–-]\s*National Institute of Technology,?\s*Kurukshetra\s*$", "", item.get("title", ""))
                html_titles[fn] = title.strip()
                if item.get("last_modified"):
                    last_modified[fn] = item["last_modified"]

    pdf_titles = {fn: _best_anchor_title(c) for fn, c in anchor_titles.items()}
    return pdf_urls, html_urls, pdf_titles, html_titles, last_modified


# ---------------------------------------------------------------------------
# PDF page extraction (runs in worker processes)
# ---------------------------------------------------------------------------

def _norm_cell(cell: Any) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def table_rows_to_markdown(rows: List[List[Any]]) -> str:
    """
    Convert raw table rows to compact markdown.

    Drops columns that are empty in every row (merged-cell artifacts), merges up to three
    leading header-like rows into one header, and removes blank rows.
    """
    norm = [[_norm_cell(c) for c in row] for row in rows if row]
    if not norm:
        return ""
    width = max(len(r) for r in norm)
    norm = [r + [""] * (width - len(r)) for r in norm]
    keep_cols = [j for j in range(width) if any(r[j] for r in norm)]
    norm = [[r[j] for j in keep_cols] for r in norm]
    norm = [r for r in norm if any(r)]
    if len(norm) < 2 or len(keep_cols) < 2:
        return ""

    def header_like(row: List[str]) -> bool:
        cells = [c for c in row if c]
        if not cells:
            return False
        numeric = sum(1 for c in cells if re.fullmatch(r"[\d.,%/()\s-]+", c))
        return numeric / len(cells) <= 0.2

    n_header = 0
    while n_header < min(3, len(norm) - 1) and header_like(norm[n_header]):
        n_header += 1
    n_header = max(n_header, 1)

    header: List[str] = []
    for j in range(len(keep_cols)):
        parts: List[str] = []
        for r in norm[:n_header]:
            if r[j] and r[j] not in parts:
                parts.append(r[j])
        header.append(" ".join(parts))

    real_header = [h for h in header if h]
    body = norm[n_header:]

    def is_numeric(cell: str) -> bool:
        return bool(re.fullmatch(r"[\d.,%/()\s-]+", cell))

    # Merged cells make PDF tables "drift": a row's values land in alternating physical
    # columns. When every data row has exactly as many values as there are named header
    # columns, re-align values to those headers. Short non-numeric rows are wrapped-text
    # continuations of the row above.
    def is_continuation(values: List[str]) -> bool:
        return len(values) <= 2 and not any(is_numeric(v) for v in values)

    row_values = [[c for c in r if c] for r in body]
    row_values = [v for v in row_values if v]
    n_cols = len(real_header)
    aligned = (
        n_cols >= 2
        and bool(row_values)
        and len(row_values[0]) == n_cols
        and all(len(v) == n_cols or is_continuation(v) for v in row_values)
    )

    rows_out: List[List[str]] = []
    if aligned:
        out_header = real_header
        for values in row_values:
            if len(values) == n_cols:
                rows_out.append(list(values))
                continue
            prev = rows_out[-1]
            target = next((k for k, v in enumerate(prev) if v and not is_numeric(v)), 0)
            prev[target] = f"{prev[target]} {' '.join(values)}".strip()
    else:
        # Fall back to physical columns with placeholder names for unnamed ones.
        out_header = [h or f"Col{j + 1}" for j, h in enumerate(header)]
        rows_out = [list(r) for r in body if any(r)]

    lines = ["| " + " | ".join(out_header) + " |", "|" + "---|" * len(out_header)]
    for r in rows_out:
        lines.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |")
    return "\n".join(lines)


def _block_inside(rect: Tuple[float, float, float, float], areas: List[Tuple[float, float, float, float]]) -> bool:
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    return any(a[0] - 2 <= cx <= a[2] + 2 and a[1] - 2 <= cy <= a[3] + 2 for a in areas)


def _order_blocks(items: List[Tuple[Tuple[float, float, float, float], str]], page_width: float) -> List[str]:
    """Reading order for single- or two-column pages; full-width items act as band separators."""
    if not items:
        return []

    def kind(r: Tuple[float, float, float, float]) -> str:
        w = r[2] - r[0]
        if w > 0.6 * page_width:
            return "full"
        if r[2] <= 0.55 * page_width:
            return "left"
        if r[0] >= 0.45 * page_width:
            return "right"
        return "full"

    kinds = [kind(r) for r, _ in items]
    if kinds.count("left") < 2 or kinds.count("right") < 2:
        return [t for _, t in sorted(items, key=lambda it: (round(it[0][1], 0), it[0][0]))]

    ordered: List[str] = []
    left: List[Tuple[Tuple[float, float, float, float], str]] = []
    right: List[Tuple[Tuple[float, float, float, float], str]] = []

    def flush() -> None:
        ordered.extend(t for _, t in sorted(left, key=lambda it: it[0][1]))
        ordered.extend(t for _, t in sorted(right, key=lambda it: it[0][1]))
        left.clear()
        right.clear()

    for (rect, text), k in sorted(zip(items, kinds), key=lambda it: it[0][0][1]):
        if k == "full":
            flush()
            ordered.append(text)
        elif k == "left":
            left.append((rect, text))
        else:
            right.append((rect, text))
    flush()
    return ordered


def _extract_page(page) -> Dict[str, Any]:
    page_area = max(page.rect.width * page.rect.height, 1.0)

    image_area = 0.0
    try:
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            image_area += max(0.0, min(x1, page.rect.x1) - max(x0, page.rect.x0)) * max(
                0.0, min(y1, page.rect.y1) - max(y0, page.rect.y0)
            )
    except Exception:
        pass
    image_coverage = min(image_area / page_area, 1.0)

    table_items: List[Tuple[Tuple[float, float, float, float], str]] = []
    try:
        for tb in page.find_tables().tables:
            md = table_rows_to_markdown(tb.extract())
            if md:
                table_items.append((tuple(tb.bbox), md))
    except Exception:
        pass
    table_rects = [r for r, _ in table_items]

    text_items: List[Tuple[Tuple[float, float, float, float], str]] = []
    for b in page.get_text("blocks"):
        if b[6] != 0:
            continue
        rect = (b[0], b[1], b[2], b[3])
        if table_rects and _block_inside(rect, table_rects):
            continue
        t = clean_text(b[4])
        if t:
            text_items.append((rect, t))

    ordered = _order_blocks(text_items + table_items, page.rect.width)
    text = clean_text("\n\n".join(ordered))
    plain_chars = sum(len(t) for _, t in text_items)
    return {
        "text": text,
        "chars": plain_chars + sum(len(t) for _, t in table_items),
        "tables": len(table_items),
        "image_coverage": round(image_coverage, 3),
    }


_MARGIN_LINES = 2
_MIN_LINES_FOR_MARGINS = 6


def _margin_key(line: str) -> str:
    s = line.lower().strip()
    # Only "page"-style footers ("Agenda 42nd BoG - Page 5") get digits normalized. Everything else
    # must repeat verbatim, so numbered content such as "BoG 49.9" item headings is never mistaken
    # for a running header. Bare page numbers are handled by _PAGE_NUMBER_LINE_RE.
    return re.sub(r"\d+", "#", s) if re.search(r"\bpage\b|\bpg\b", s) else s


def _margin_indices(n_lines: int) -> List[int]:
    if n_lines < _MIN_LINES_FOR_MARGINS:
        return []
    return list(range(_MARGIN_LINES)) + list(range(n_lines - _MARGIN_LINES, n_lines))


def remove_repeating_margins(page_texts: List[str]) -> List[str]:
    """Drop running headers/footers (lines repeated in page margins) and bare page-number lines."""
    n = len(page_texts)
    split = [t.splitlines() for t in page_texts]
    counts: Counter = Counter()
    for lines in split:
        counts.update({_margin_key(lines[i]) for i in _margin_indices(len(lines)) if lines[i].strip()})
    threshold = max(3, int(0.4 * n))
    repeating = {k for k, c in counts.items() if c >= threshold and len(k) <= 160} if n >= 4 else set()

    out = []
    for lines in split:
        margins = set(_margin_indices(len(lines)))
        edge = {0, len(lines) - 1}
        kept = []
        for idx, line in enumerate(lines):
            if idx in margins and _margin_key(line) in repeating:
                continue
            if (idx in margins or idx in edge) and _PAGE_NUMBER_LINE_RE.match(line):
                continue
            kept.append(line)
        out.append(clean_text("\n".join(kept)))
    return out


def extract_pdf_file(pdf_path: str) -> Dict[str, Any]:
    """Extract every page of a PDF (worker-process entry point). Uses the content-hash cache."""
    import pymupdf  # imported in the worker; PyMuPDF must be loadable by this interpreter

    path = Path(pdf_path)
    sha1 = file_sha1(path)
    cache_file = EXTRACT_CACHE_DIR / f"{sha1}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("version") == EXTRACTOR_VERSION:
            cached["filename"] = path.name
            return cached

    pages: List[Dict[str, Any]] = []
    error = ""
    try:
        with pymupdf.open(path) as doc:
            for idx, page in enumerate(doc.pages(), start=1):
                try:
                    info = _extract_page(page)
                except Exception as exc:  # keep going on a single broken page
                    info = {"text": "", "chars": 0, "tables": 0, "image_coverage": 1.0, "error": str(exc)}
                info["page"] = idx
                pages.append(info)
        texts = remove_repeating_margins([p["text"] for p in pages])
        for p, t in zip(pages, texts):
            p["text"] = t
    except Exception as exc:
        error = str(exc)

    result = {"version": EXTRACTOR_VERSION, "sha1": sha1, "filename": path.name, "pages": pages, "error": error}
    EXTRACT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# HTML extraction
# ---------------------------------------------------------------------------

_MAIN_SELECTORS = ["main", "article", "div.entry-content", "div#content", "div.content", "div#primary"]


def html_main_text(raw_html: str) -> str:
    """Extract the main content region of an HTML page (navigation/header/footer removed)."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "header", "footer", "form", "iframe"]):
        tag.decompose()
    for selector in _MAIN_SELECTORS:
        node = soup.select_one(selector)
        if node and len(node.get_text(strip=True)) > 200:
            return clean_text(node.get_text(separator="\n", strip=True))
    body = soup.body or soup
    return clean_text(body.get_text(separator="\n", strip=True))


def process_html_files(
    html_dir: Path,
    html_urls: Dict[str, str],
    html_titles: Optional[Dict[str, str]] = None,
    last_modified: Optional[Dict[str, str]] = None,
) -> List[ExtractedPage]:
    """
    Extract crawled HTML and `.txt` webpage dumps.

    Site-wide boilerplate (menus, footers) is removed by dropping lines that appear on a large
    share of pages, which also works for older flattened `.txt` dumps.
    """
    html_titles = html_titles or {}
    last_modified = last_modified or {}
    if not html_dir.exists():
        return []

    raw_pages: List[Tuple[Path, str]] = []
    for filepath in sorted(html_dir.iterdir()):
        suffix = filepath.suffix.lower()
        if not filepath.is_file() or suffix not in (".txt", ".html", ".htm"):
            continue
        raw = filepath.read_text(encoding="utf-8", errors="replace")
        text = html_main_text(raw) if suffix in (".html", ".htm") else clean_text(raw)
        raw_pages.append((filepath, text))

    n = len(raw_pages)
    line_df: Counter = Counter()
    for _, text in raw_pages:
        line_df.update({l.strip().lower() for l in text.splitlines() if l.strip()})
    boilerplate = (
        {l for l, c in line_df.items() if c >= max(3, int(0.3 * n))} if n >= 5 else set()
    )

    documents: List[ExtractedPage] = []
    for filepath, text in raw_pages:
        if boilerplate:
            text = clean_text("\n".join(l for l in text.splitlines() if l.strip().lower() not in boilerplate))
        if len(text) < 40:
            continue
        title, category, doc_date, year = infer_metadata(
            filepath.name, html_titles.get(filepath.name, ""), text, last_modified.get(filepath.name, "")
        )
        documents.append(
            ExtractedPage(
                text=text,
                source=filepath.name,
                page=1,
                url=html_urls.get(filepath.name, ""),
                doc_type="html",
                title=title,
                category=category,
                doc_date=doc_date,
                year=year,
                extraction="html",
            )
        )
    return documents


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _load_ocr_cache(sha1: str) -> Dict[str, Dict[str, Any]]:
    path = OCR_CACHE_DIR / f"{sha1}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("pages", {})
    except (json.JSONDecodeError, OSError):
        return {}


def run_extraction(force: bool = False, include_html: bool = True, workers: int = 12) -> List[ExtractedPage]:
    """Extract all PDFs + HTML, merge cached OCR, queue pages needing OCR, persist results."""
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if force:
        for f in EXTRACT_CACHE_DIR.glob("*.json"):
            f.unlink()

    if not PDF_DIR.exists():
        raise FileNotFoundError(f"PDF folder not found: {PDF_DIR}")

    pdf_urls, html_urls, pdf_titles, html_titles, last_modified = load_url_mappings()
    pdf_paths = sorted(p for p in PDF_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")

    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(extract_pdf_file, str(p)): p for p in pdf_paths}
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"PDF extraction failed ({futures[fut].name}): {exc}")
            if i % 25 == 0 or i == len(futures):
                print(f"  extracted {i}/{len(futures)} PDFs")
    results.sort(key=lambda r: r["filename"])

    html_docs = process_html_files(HTML_DIR, html_urls, html_titles, last_modified) if include_html else []

    vocabulary = build_vocabulary(
        [p["text"] for r in results for p in r["pages"]] + [d.text for d in html_docs]
    )
    VOCABULARY_PATH.write_text(json.dumps(sorted(vocabulary)), encoding="utf-8")

    documents: List[ExtractedPage] = []
    ocr_queue: List[Dict[str, Any]] = []
    privacy_stats: Dict[str, Dict[str, int]] = {}
    counters = Counter()

    for result in results:
        filename, sha1 = result["filename"], result["sha1"]
        ocr_pages = _load_ocr_cache(sha1)
        final_pages: List[Tuple[int, str, str, float]] = []

        for p in result["pages"]:
            page_no, text = p["page"], p.get("text", "")
            quality = real_word_ratio(text, vocabulary)
            no_text = len(text) < MIN_TEXT_CHARS
            bad_layer = (not no_text) and p.get("image_coverage", 0) >= 0.5 and quality < REOCR_QUALITY_THRESHOLD
            method = "text"

            if no_text and p.get("image_coverage", 0) < 0.2:
                counters["blank_pages"] += 1
                continue

            if no_text or bad_layer:
                cached = ocr_pages.get(str(page_no))
                if cached is None:
                    ocr_queue.append(
                        {"file": filename, "sha1": sha1, "page": page_no,
                         "reason": "no_text" if no_text else "bad_text_layer"}
                    )
                    counters["ocr_pending"] += 1
                else:
                    ocr_text = clean_text(cached.get("text", ""))
                    ocr_quality = real_word_ratio(ocr_text, vocabulary)
                    if len(ocr_text) >= MIN_TEXT_CHARS and (no_text or ocr_quality > quality + 0.05):
                        text, quality, method = ocr_text, ocr_quality, "ocr"
                        counters["ocr_used"] += 1

            if quality < 0.9:
                text = clean_text(drop_garbled_lines(text, vocabulary))
            text, stats = scrub_student_records(text)
            if stats["tables_removed"] or stats["lines_removed"]:
                privacy_stats[f"{filename}#p{page_no}"] = stats
            if len(text) < 20:
                continue
            final_pages.append((page_no, text, method, quality))

        if not final_pages:
            counters["pdfs_without_text"] += 1
            continue

        first_text = final_pages[0][1]
        title, category, doc_date, year = infer_metadata(
            filename, pdf_titles.get(filename, ""), first_text, last_modified.get(filename, "")
        )
        for page_no, text, method, quality in final_pages:
            documents.append(
                ExtractedPage(
                    text=text,
                    source=filename,
                    page=page_no,
                    url=pdf_urls.get(filename, ""),
                    doc_type="pdf",
                    title=title,
                    category=category,
                    doc_date=doc_date,
                    year=year,
                    extraction=method,  # type: ignore[arg-type]
                    quality=round(max(0.0, min(1.0, quality)), 3),
                )
            )

    for d in html_docs:
        text, stats = scrub_student_records(d.text)
        if stats["tables_removed"] or stats["lines_removed"]:
            privacy_stats[d.source] = stats
        d.text = text
        documents.append(d)

    # Refresh human-readable per-page dumps.
    for old in EXTRACTED_DIR.glob("*_page_*.txt"):
        old.unlink()
    for page in documents:
        stem = os.path.splitext(page.source)[0]
        (EXTRACTED_DIR / f"{stem}_page_{page.page}.txt").write_text(page.text, encoding="utf-8")

    EXTRACTED_RAW_PATH.write_text(
        json.dumps([d.model_dump() for d in documents], indent=1, ensure_ascii=False), encoding="utf-8"
    )
    OCR_QUEUE_PATH.write_text(json.dumps(ocr_queue, indent=1), encoding="utf-8")
    PRIVACY_REPORT_PATH.write_text(
        json.dumps(
            {
                "pages_affected": len(privacy_stats),
                "tables_removed": sum(s["tables_removed"] for s in privacy_stats.values()),
                "lines_removed": sum(s["lines_removed"] for s in privacy_stats.values()),
                "by_page": privacy_stats,
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    pdf_pages = sum(1 for d in documents if d.doc_type == "pdf")
    print(
        f"Extraction complete: {pdf_pages} PDF pages from {len(results)} PDFs, {len(html_docs)} HTML pages | "
        f"OCR used: {counters['ocr_used']}, OCR pending: {counters['ocr_pending']} (queue -> {OCR_QUEUE_PATH.name}) | "
        f"blank pages skipped: {counters['blank_pages']} | PDFs with no text yet: {counters['pdfs_without_text']} | "
        f"privacy-scrubbed pages: {len(privacy_stats)}"
    )
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text & tables from crawled PDFs and HTML.")
    parser.add_argument("--force", action="store_true", help="Ignore the per-PDF extraction cache.")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML pages in data/html.")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()
    run_extraction(force=args.force, include_html=not args.no_html, workers=args.workers)


if __name__ == "__main__":
    main()
