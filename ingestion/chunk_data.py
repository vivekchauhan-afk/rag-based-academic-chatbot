"""
Token-aware, structure-aware chunking.

* Chunk size is measured in tokens of the *embedding model's* tokenizer, so nothing is
  silently truncated at embedding time (default 320 body tokens + a short provenance header).
* Sentence splitting protects abbreviations (Dr., Rs., Engg., B.Tech.), initials, decimals and
  agenda numbers (S34.01, 08.03.2013).
* Markdown tables are split row-wise and every piece repeats the column header row.
* Each chunk carries a provenance header — `title | date | page N | section` — that is embedded
  and reranked with the text and shown to the LLM, so evidence is attributable and datable.
"""

import argparse
import json
import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence

from config import CHUNKS_PATH, EXTRACTED_RAW_PATH, PROCESSED_DIR, settings
from schemas.documents import DocumentChunk

MAX_TOKENS = settings.chunk_max_tokens
OVERLAP_TOKENS = settings.chunk_overlap_tokens
MIN_TAIL_TOKENS = 40

# Kept for backwards compatibility with older callers/tests (word-based API).
MAX_WORDS = 300

_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sh", "shri", "smt", "km", "kum", "rs", "re", "no", "nos", "sr", "st",
    "jr", "govt", "deptt", "dept", "engg", "admn", "estt", "acad", "asstt", "asst", "assoc", "i.e", "e.g",
    "etc", "viz", "vs", "w.e.f", "wef", "p.m", "a.m", "approx", "fig", "ref", "sec", "cl", "para", "regd",
    "b.tech", "m.tech", "b.e", "m.e", "b.sc", "m.sc", "ph.d", "b.arch", "m.b.a", "m.c.a", "hon'ble", "honble",
    "u/s", "ltd", "pvt", "co", "corp", "inc", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "vol", "pp", "ed", "eds", "max", "min", "avg", "dt", "dtd", "s.no", "sl",
}

_SENT_BOUNDARY_RE = re.compile(r"([.!?])(\s+)(?=[\"'(\[]?[A-Z0-9ऀ-ॿ])")
_HEADING_RE = re.compile(
    r"^(?:item\s*no\.?\s*[\w.]+|agenda\s+item\s*[\w.]*|bog\s*\d+\.\d+|s\s?\d+\.\d+|annexure[\s-]*[\w.]*|"
    r"chapter\s+\w+|section\s+\w+|appendix\s+\w+)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_token_counter() -> Callable[[Sequence[str]], List[int]]:
    """Return a batch token counter for the embedding model; word-based fallback when offline."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(settings.embedding_model)

        def count(texts: Sequence[str]) -> List[int]:
            # Batched so memory stays flat even when counting the whole corpus.
            lengths: List[int] = []
            items = list(texts)
            for i in range(0, len(items), 1024):
                enc = tok(
                    items[i : i + 1024],
                    add_special_tokens=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]
                lengths.extend(len(ids) for ids in enc)
            return lengths

        return count
    except Exception as exc:  # pragma: no cover - depends on local model cache
        print(f"Tokenizer unavailable ({exc}); falling back to ~1.4 tokens/word estimate.")

        def approx(texts: Sequence[str]) -> List[int]:
            return [int(len(t.split()) * 1.4) + 1 for t in texts]

        return approx


def count_tokens(texts: Sequence[str]) -> List[int]:
    return _get_token_counter()(texts)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Collapse all whitespace and strip null bytes."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()


def split_sentences(text: str) -> List[str]:
    """Split a paragraph into sentences without breaking on abbreviations, initials or numbers."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    sentences: List[str] = []
    start = 0
    for m in _SENT_BOUNDARY_RE.finditer(cleaned):
        end = m.end(1)
        before = cleaned[start:end]
        last_token = before.split()[-1] if before.split() else ""
        word = last_token.rstrip(".!?").lower().lstrip("(\"'")
        if m.group(1) == "." and (
            word in _ABBREVIATIONS
            or re.fullmatch(r"[a-z]", word)  # initials: A. K. Singh
            or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", word)  # i.e / B.Tech style tokens
            or re.fullmatch(r"\(?[ivxlc\d]{1,4}\)?", word)  # list markers: 1. (ii).
        ):
            continue
        sentence = cleaned[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = m.end()
    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_paragraphs(text: str) -> List[str]:
    if not text:
        return []
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def remove_page_markers(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"=+\s*PAGE\s*\d+\s*=+", "", text, flags=re.IGNORECASE).strip()


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 120 or s.startswith("|"):
        return False
    if _HEADING_RE.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 6 and s.upper() == s and len(s.split()) <= 14


def _segments(text: str) -> List[Dict[str, object]]:
    """Split page text into ordered prose / table segments, tracking the current section heading."""
    out: List[Dict[str, object]] = []
    section = ""
    for para in split_paragraphs(text):
        lines = para.splitlines()
        if lines and all(l.lstrip().startswith("|") for l in lines):
            out.append({"kind": "table", "lines": lines, "section": section})
            continue
        # Paragraphs can mix a table with prose lines; split them apart.
        buf: List[str] = []
        table_buf: List[str] = []
        for line in lines:
            if line.lstrip().startswith("|"):
                if buf:
                    out.append({"kind": "prose", "text": "\n".join(buf), "section": section})
                    buf = []
                table_buf.append(line)
                continue
            if table_buf:
                out.append({"kind": "table", "lines": table_buf, "section": section})
                table_buf = []
            if _is_heading(line):
                section = clean_text(line)[:100]
            buf.append(line)
        if buf:
            out.append({"kind": "prose", "text": "\n".join(buf), "section": section})
        if table_buf:
            out.append({"kind": "table", "lines": table_buf, "section": section})
    return out


# ---------------------------------------------------------------------------
# Chunk builders
# ---------------------------------------------------------------------------

_CAPTION_MAX_WORDS = 40


def table_caption(prose: str) -> str:
    """
    The short text right above a table ("Fee Structure for ... Income Greater than 5 Lakhs"),
    repeated in every piece of the table so each row keeps its context. Pages often hold several
    tables with the same rows (one per income group, batch or programme) that differ only by
    caption; without it the LLM cannot tell them apart. Returns "" when the text is too long to
    be a caption.
    """
    lines = [clean_text(l) for l in prose.splitlines() if l.strip()]
    if not lines:
        return ""
    whole = " ".join(lines)
    if len(whole.split()) <= _CAPTION_MAX_WORDS:
        return whole
    last = lines[-1]
    return last if len(last.split()) <= _CAPTION_MAX_WORDS else ""


def split_table_block(paragraph: str, max_words: int = MAX_WORDS, max_tokens: Optional[int] = None) -> List[str]:
    """
    Split a table into pieces that each repeat the header.

    Accepts markdown tables (`| a | b |` + `|---|`) and legacy `TABLE DATA` blocks.
    """
    lines = [l.rstrip() for l in paragraph.splitlines() if l.strip()]
    if not lines:
        return []

    if lines[0].upper().startswith("TABLE DATA"):
        header_lines = [lines[0]]
        rows = lines[1:]
    elif len(lines) >= 2 and re.fullmatch(r"\|(?:\s*:?-{3,}:?\s*\|)+", lines[1].replace(" ", "")):
        header_lines = lines[:2]
        rows = lines[2:]
    else:
        header_lines = []
        rows = lines
    if not rows:
        return ["\n".join(header_lines)] if header_lines else []

    if max_tokens is None:
        size = lambda s: len(s.split())  # noqa: E731 - word mode for legacy callers
        limit = max_words
    else:
        cache = dict(zip(rows + header_lines, count_tokens(rows + header_lines)))
        size = lambda s: cache.get(s) or count_tokens([s])[0]  # noqa: E731
        limit = max_tokens

    header_size = sum(size(h) for h in header_lines)
    pieces: List[str] = []
    current: List[str] = []
    current_size = header_size

    for row in rows:
        row_size = size(row)
        if row_size + header_size > limit:
            if current:
                pieces.append("\n".join(header_lines + current))
                current, current_size = [], header_size
            words = row.split()
            step = max(1, int(len(words) * (limit - header_size) / max(row_size, 1)))
            for i in range(0, len(words), step):
                pieces.append("\n".join(header_lines + [" ".join(words[i : i + step])]))
            continue
        if current and current_size + row_size > limit:
            pieces.append("\n".join(header_lines + current))
            current, current_size = [], header_size
        current.append(row)
        current_size += row_size

    if current:
        pieces.append("\n".join(header_lines + current))
    return pieces


def _prose_chunks(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    return _pack_sentences(split_sentences(text), max_tokens, overlap_tokens)


def _pack_sentences(sentences: List[str], max_tokens: int, overlap_tokens: int) -> List[str]:
    """Greedily pack sentences into chunks of <= max_tokens with a sentence-level overlap."""
    if not sentences:
        return []
    sizes = count_tokens(sentences)
    chunks: List[str] = []
    current: List[int] = []  # indices into sentences
    current_size = 0

    def flush() -> None:
        if current:
            chunks.append(" ".join(sentences[i] for i in current))

    for i, (sentence, size) in enumerate(zip(sentences, sizes)):
        if size > max_tokens:
            flush()
            current, current_size = [], 0
            words = sentence.split()
            step = max(1, int(len(words) * max_tokens / size))
            for w in range(0, len(words), step):
                chunks.append(" ".join(words[w : w + step]))
            continue
        if current and current_size + size > max_tokens:
            flush()
            overlap: List[int] = []
            ov_size = 0
            for j in reversed(current):
                if ov_size + sizes[j] > overlap_tokens:
                    break
                overlap.insert(0, j)
                ov_size += sizes[j]
            current, current_size = overlap, ov_size
        current.append(i)
        current_size += size
    flush()

    # Merge a tiny tail into the previous chunk instead of indexing a fragment.
    if len(chunks) >= 2:
        tail_size = count_tokens([chunks[-1]])[0]
        if tail_size < MIN_TAIL_TOKENS:
            chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
            chunks.pop()
    return chunks


def _enforce_limit(pieces: List[str], limit: int) -> List[str]:
    """Split any piece still above `limit` tokens (e.g. one enormous table row) by words."""
    out: List[str] = []
    sizes = count_tokens(pieces)
    for piece, size in zip(pieces, sizes):
        if size <= limit:
            out.append(piece)
            continue
        words = piece.split(" ")
        n_parts = size // limit + 1
        step = max(1, len(words) // n_parts + 1)
        parts = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
        out.extend(_enforce_limit(parts, limit) if len(parts) > 1 else parts)
    return out


def _provenance_header(doc: Dict, section: str) -> str:
    title = str(doc.get("title") or doc.get("source") or "").strip()
    when = str(doc.get("doc_date") or (doc.get("year") or "")).strip()
    parts = [title]
    if when:
        parts.append(when)
    if doc.get("doc_type") == "pdf" and doc.get("page") not in (None, ""):
        parts.append(f"page {doc.get('page')}")
    if section and section.lower() not in title.lower():
        parts.append(section)
    return " | ".join(p for p in parts if p)


def chunk_documents(
    documents: List[Dict],
    max_words: int = MAX_WORDS,
    overlap_sentences: int = 1,
    max_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> List[DocumentChunk]:
    """
    Chunk extracted pages into deduplicated `DocumentChunk`s.

    `max_tokens` (default: settings) controls size; `max_words`/`overlap_sentences` are accepted
    for backwards compatibility and only used when `max_tokens` is explicitly set to 0.
    """
    max_tokens = MAX_TOKENS if max_tokens is None else max_tokens
    overlap_tokens = OVERLAP_TOKENS if overlap_tokens is None else overlap_tokens
    if max_tokens <= 0:  # legacy word mode
        max_tokens = int(max_words * 1.4)
        overlap_tokens = 0 if overlap_sentences <= 0 else 40

    raw_chunks: List[DocumentChunk] = []
    origin: List[int] = []  # index of the input document each raw chunk came from
    for doc_idx, doc in enumerate(documents):
        text = remove_page_markers(str(doc.get("text") or ""))
        if not text:
            continue
        base = {
            "source": str(doc.get("source") or "Unknown"),
            "page": doc.get("page", ""),
            "url": str(doc.get("url") or ""),
            "doc_type": str(doc.get("doc_type") or "pdf"),
            "title": str(doc.get("title") or ""),
            "category": str(doc.get("category") or "general"),
            "doc_date": str(doc.get("doc_date") or ""),
            "year": doc.get("year"),
            "extraction": str(doc.get("extraction") or "text"),
        }
        def emit(pieces: List[str], section: str, is_table: bool, doc=doc, base=base, doc_idx=doc_idx) -> None:
            header = _provenance_header(doc, section)
            for piece in _enforce_limit(pieces, max_tokens + 32):
                if piece.strip():
                    raw_chunks.append(
                        DocumentChunk(
                            id=len(raw_chunks) + 1, text=piece.strip(), header=header, is_table=is_table, **base
                        )
                    )
                    origin.append(doc_idx)

        # Consecutive prose blocks on a page are packed together (PDF text blocks are often a
        # single line or paragraph); a new chunk starts at a section change only once the
        # pending text is substantial, so headings stay with their content.
        pending: List[str] = []
        pending_tokens = 0
        pending_section = ""

        def flush_prose() -> None:
            nonlocal pending, pending_tokens
            if pending:
                emit(_pack_sentences(pending, max_tokens, overlap_tokens), pending_section, False)
            pending, pending_tokens = [], 0

        previous: Optional[Dict[str, object]] = None
        for seg in _segments(text):
            section = str(seg.get("section") or "")
            if seg["kind"] == "table":
                flush_prose()
                caption = table_caption(str(previous["text"])) if previous and previous["kind"] == "prose" else ""
                budget = max_tokens - (count_tokens([caption])[0] if caption else 0)
                pieces = split_table_block("\n".join(seg["lines"]), max_tokens=max(budget, max_tokens // 2))  # type: ignore[arg-type]
                if caption:
                    pieces = [f"{caption}\n{piece}" for piece in pieces]
                emit(pieces, section, True)
                previous = seg
                continue
            previous = seg
            sentences = split_sentences(str(seg["text"]))
            if not sentences:
                continue
            if pending and section != pending_section and pending_tokens >= max_tokens // 3:
                flush_prose()
            if not pending:
                pending_section = section
            pending.extend(sentences)
            pending_tokens += sum(count_tokens(sentences))
        flush_prose()

    # Merge consecutive tiny prose chunks from the same input page (e.g. short paragraphs).
    merged: List[DocumentChunk] = []
    sizes = count_tokens([c.text for c in raw_chunks])
    merged_sizes: List[int] = []
    merged_origin: List[int] = []
    for chunk, size, src_doc in zip(raw_chunks, sizes, origin):
        if (
            merged
            and merged_origin[-1] == src_doc
            and not chunk.is_table
            and not merged[-1].is_table
            and (size < MIN_TAIL_TOKENS or merged_sizes[-1] < MIN_TAIL_TOKENS)
            and merged_sizes[-1] + size <= max_tokens
        ):
            merged[-1].text = f"{merged[-1].text}\n{chunk.text}"
            merged_sizes[-1] += size
            continue
        merged.append(chunk)
        merged_sizes.append(size)
        merged_origin.append(src_doc)

    # Deduplicate (prefer chunks with a URL), then renumber.
    unique: List[DocumentChunk] = []
    seen: Dict[str, int] = {}
    for chunk in merged:
        key = " ".join(chunk.text.lower().split())
        if not key:
            continue
        if key not in seen:
            seen[key] = len(unique)
            unique.append(chunk)
        elif not unique[seen[key]].url and chunk.url:
            unique[seen[key]] = chunk
    for idx, chunk in enumerate(unique, start=1):
        chunk.id = idx
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk extracted documents into all_chunks.json.")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    args = parser.parse_args()

    if not EXTRACTED_RAW_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {EXTRACTED_RAW_PATH}. Run ingestion/extract_data.py first.")

    documents = json.loads(EXTRACTED_RAW_PATH.read_text(encoding="utf-8"))
    chunks = chunk_documents(documents, max_tokens=args.max_tokens, overlap_tokens=args.overlap_tokens)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps([c.model_dump() for c in chunks], indent=1, ensure_ascii=False), encoding="utf-8")

    sizes = sorted(count_tokens([c.indexed_text for c in chunks]))
    p50 = sizes[len(sizes) // 2] if sizes else 0
    p99 = sizes[int(len(sizes) * 0.99)] if sizes else 0
    tables = sum(1 for c in chunks if c.is_table)
    print(
        f"Chunking complete: {len(chunks)} chunks ({tables} table chunks) | indexed tokens p50={p50} "
        f"p99={p99} max={sizes[-1] if sizes else 0} -> {CHUNKS_PATH}"
    )


if __name__ == "__main__":
    main()
