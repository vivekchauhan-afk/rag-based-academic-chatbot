"""
GPU OCR for scanned PDF pages queued by `ingestion/extract_data.py`.

* Renders pages with pypdfium2 and recognises text with EasyOCR (CUDA when available).
* English model by default; pages whose English read is mostly non-words are retried with the
  English+Hindi model and kept when they contain substantial Devanagari.
* Results are cached per PDF content hash in `processed/ocr_cache/<sha1>.json` after every
  page, so the job is resumable. Re-run `extract_data` afterwards to merge OCR text.

    py -3.12 -m ingestion.ocr_pages [--workers 2] [--limit 50]
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from typing import Dict, List, Set

from config import OCR_CACHE_DIR, OCR_QUEUE_PATH, PDF_DIR, VOCABULARY_PATH, settings


def _load_cache(sha1: str) -> Dict:
    path = OCR_CACHE_DIR / f"{sha1}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"sha1": sha1, "pages": {}}


def _save_cache(sha1: str, data: Dict) -> None:
    path = OCR_CACHE_DIR / f"{sha1}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _devanagari_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "ऀ" <= c <= "ॿ") / len(letters)


def _worker(
    worker_id: int, jobs: List[Dict], dpi: int, languages: List[str], progress, canvas: int = 1280, n_workers: int = 1
) -> None:
    import easyocr
    import pypdfium2 as pdfium
    import torch

    from ingestion.text_quality import real_word_ratio

    vocabulary: Set[str] = set(json.loads(VOCABULARY_PATH.read_text(encoding="utf-8"))) if VOCABULARY_PATH.exists() else set()
    gpu = torch.cuda.is_available()
    if gpu:
        # Cap this process's share of VRAM. Without a cap the caching allocator grows with varying
        # page sizes until VRAM is full; Windows then silently spills into system RAM and OCR
        # slows down ~10x. With a cap, PyTorch frees cached blocks before exceeding it.
        torch.cuda.set_per_process_memory_fraction(0.6 / max(1, n_workers))
    reader = easyocr.Reader(languages, gpu=gpu, verbose=False)
    reader_hi = None
    pages_done = 0

    for job in jobs:
        sha1, filename, pages = job["sha1"], job["file"], job["pages"]
        cache = _load_cache(sha1)
        cache["file"] = filename
        try:
            pdf = pdfium.PdfDocument(str(PDF_DIR / filename))
        except Exception as exc:
            print(f"[w{worker_id}] cannot open {filename}: {exc}", flush=True)
            progress.value += len(pages)
            continue

        for page_no in pages:
            if str(page_no) in cache["pages"]:
                progress.value += 1
                continue
            try:
                # pypdfium2 takes a fractional scale; its type hint says int.
                image = pdf[page_no - 1].render(scale=dpi / 72).to_numpy()  # pyright: ignore[reportArgumentType]
                opts = {"paragraph": True, "detail": 0, "batch_size": 32, "canvas_size": canvas}
                text = "\n".join(str(t) for t in reader.readtext(image, **opts))
                lang = "en"
                if real_word_ratio(text, vocabulary) < 0.4:
                    if reader_hi is None:
                        reader_hi = easyocr.Reader(["en", "hi"], gpu=gpu, verbose=False)
                    text_hi = "\n".join(str(t) for t in reader_hi.readtext(image, **opts))
                    if _devanagari_share(text_hi) >= 0.3:
                        text, lang = text_hi, "en+hi"
                cache["pages"][str(page_no)] = {"text": text, "lang": lang, "dpi": dpi}
            except Exception as exc:
                # Not cached, so a later run retries the page (e.g. after a transient CUDA OOM).
                print(f"[w{worker_id}] {filename} p{page_no}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                if gpu:
                    torch.cuda.empty_cache()
                progress.value += 1
                continue
            _save_cache(sha1, cache)
            progress.value += 1
            pages_done += 1
            if gpu and pages_done % 25 == 0:
                torch.cuda.empty_cache()
        pdf.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=settings.ocr_workers)
    parser.add_argument("--dpi", type=int, default=settings.ocr_dpi)
    parser.add_argument("--limit", type=int, default=None, help="OCR at most N pages (testing).")
    parser.add_argument(
        "--canvas", type=int, default=1280,
        help="Max detector canvas (px). 1280 is ~6x faster than EasyOCR's 2560 default at equal quality.",
    )
    args = parser.parse_args()

    if not OCR_QUEUE_PATH.exists():
        raise SystemExit(f"No OCR queue at {OCR_QUEUE_PATH}; run `extract_data` first.")
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    queue = json.loads(OCR_QUEUE_PATH.read_text(encoding="utf-8"))
    by_file: Dict[str, Dict] = {}
    pending = 0
    for item in queue:
        cache = _load_cache(item["sha1"])
        if str(item["page"]) in cache["pages"]:
            continue
        job = by_file.setdefault(item["sha1"], {"sha1": item["sha1"], "file": item["file"], "pages": []})
        job["pages"].append(item["page"])
        pending += 1
        if args.limit and pending >= args.limit:
            break

    if not pending:
        print("OCR queue is empty or fully cached.")
        return

    # Balance files across workers by page count (largest first).
    jobs = sorted(by_file.values(), key=lambda j: len(j["pages"]), reverse=True)
    buckets: List[List[Dict]] = [[] for _ in range(max(1, args.workers))]
    loads = [0] * len(buckets)
    for job in jobs:
        i = loads.index(min(loads))
        buckets[i].append(job)
        loads[i] += len(job["pages"])

    print(f"OCR: {pending} pages across {len(jobs)} PDFs with {len(buckets)} worker(s) at {args.dpi} dpi")
    ctx = mp.get_context("spawn")
    progress = ctx.Value("i", 0)
    procs = [
        ctx.Process(target=_worker, args=(i, b, args.dpi, settings.ocr_languages, progress, args.canvas, len(buckets)), daemon=True)
        for i, b in enumerate(buckets) if b
    ]
    for p in procs:
        p.start()

    start = time.time()
    last = -1
    while any(p.is_alive() for p in procs):
        time.sleep(15)
        done = progress.value
        if done != last:
            rate = done / max(time.time() - start, 1e-6)
            eta = (pending - done) / rate / 60 if rate > 0 else float("inf")
            print(f"  {done}/{pending} pages | {rate:.2f} pages/s | ETA {eta:.0f} min", flush=True)
            last = done
    for p in procs:
        p.join()
    print(f"OCR finished: {progress.value}/{pending} pages in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
