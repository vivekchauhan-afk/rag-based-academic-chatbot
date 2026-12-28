"""
One-command ingestion: crawl -> extract -> OCR -> extract (merge OCR) -> chunk -> embed/index.

Each stage runs as a subprocess so it can use a different interpreter when needed (for example,
when PyMuPDF only loads in one Python installation and CUDA PyTorch lives in another):

    INGEST_PYTHON  interpreter for PDF extraction (needs PyMuPDF)     default: this interpreter
    GPU_PYTHON     interpreter for OCR, chunking and embeddings       default: this interpreter

Examples (PowerShell):
    $env:INGEST_PYTHON = "py -3.10"; py -3.12 ingest.py
    py -3.12 ingest.py --crawl            # refresh from the website first (incremental)
    py -3.12 ingest.py --skip-ocr         # fast rebuild without OCR'ing newly queued pages
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from typing import List

from config import OCR_QUEUE_PATH, OCR_CACHE_DIR


def _python(env_var: str) -> List[str]:
    value = os.environ.get(env_var, "").strip()
    return shlex.split(value, posix=False) if value else [sys.executable]


def _run(label: str, cmd: List[str]) -> None:
    print(f"\n=== {label}: {' '.join(cmd)}", flush=True)
    start = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        raise SystemExit(f"Stage '{label}' failed with exit code {result.returncode}.")
    print(f"=== {label} done in {time.time() - start:.0f}s", flush=True)


def _pending_ocr_pages() -> int:
    if not OCR_QUEUE_PATH.exists():
        return 0
    queue = json.loads(OCR_QUEUE_PATH.read_text(encoding="utf-8"))
    pending = 0
    cache: dict = {}
    for item in queue:
        sha1 = item["sha1"]
        if sha1 not in cache:
            path = OCR_CACHE_DIR / f"{sha1}.json"
            cache[sha1] = json.loads(path.read_text(encoding="utf-8")).get("pages", {}) if path.exists() else {}
        pending += str(item["page"]) not in cache[sha1]
    return pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crawl", action="store_true", help="Run the incremental website crawler first.")
    parser.add_argument("--max-pages", type=int, default=500)
    parser.add_argument("--skip-ocr", action="store_true", help="Do not OCR newly queued pages.")
    parser.add_argument("--force-extract", action="store_true", help="Ignore the per-PDF extraction cache.")
    args = parser.parse_args()

    ingest_py, gpu_py = _python("INGEST_PYTHON"), _python("GPU_PYTHON")

    if args.crawl:
        _run("crawl", gpu_py + ["-m", "ingestion.website_crawler", "--max-pages", str(args.max_pages)])

    extract_cmd = ingest_py + ["-W", "ignore", "-m", "ingestion.extract_data"] + (["--force"] if args.force_extract else [])
    _run("extract", extract_cmd)

    if not args.skip_ocr and _pending_ocr_pages():
        _run("ocr", gpu_py + ["-W", "ignore", "-m", "ingestion.ocr_pages"])
        _run("extract (merge OCR)", ingest_py + ["-W", "ignore", "-m", "ingestion.extract_data"])

    _run("chunk", gpu_py + ["-W", "ignore", "-m", "ingestion.chunk_data"])
    _run("index", gpu_py + ["-W", "ignore", "build_vector_db.py"])
    print("\nIngestion complete. A running backend loads the new index automatically.")


if __name__ == "__main__":
    main()
