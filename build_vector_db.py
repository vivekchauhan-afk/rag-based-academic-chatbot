"""
Build the FAISS vector index, chunk metadata, and an index manifest from all_chunks.json.

Incremental: vectors of chunks whose text did not change are reused from the previous index (it is
its own embedding cache, keyed by sha1(model + indexed text)), so a refresh after a few new uploads
embeds only the new chunks. Files are written atomically and the manifest last, so a running backend
that hot-reloads on manifest changes never sees a half-written index.

    py -3.12 build_vector_db.py            # incremental
    py -3.12 build_vector_db.py --full     # re-embed everything
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np

from config import CHUNKS_PATH, FAISS_INDEX_PATH, INDEX_INFO_PATH, METADATA_PATH, VECTOR_DB_DIR, settings
from schemas.documents import DocumentChunk


def chunk_key(model_name: str, indexed_text: str) -> str:
    return hashlib.sha1(f"{model_name}\x00{indexed_text}".encode("utf-8")).hexdigest()


def previous_vectors(model_name: str, dim: int) -> Dict[str, np.ndarray]:
    """Vectors from the current on-disk index, keyed by chunk_key. Empty when not reusable."""
    if not (FAISS_INDEX_PATH.exists() and METADATA_PATH.exists() and INDEX_INFO_PATH.exists()):
        return {}
    try:
        info = json.loads(INDEX_INFO_PATH.read_text(encoding="utf-8"))
        if info.get("embedding_model") != model_name:
            return {}
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        if index.d != dim:
            return {}
        with open(METADATA_PATH, "rb") as f:
            metadata = pickle.load(f)
        if len(metadata) != index.ntotal:
            return {}
        vectors = index.reconstruct_n(0, index.ntotal)
    except Exception as exc:  # corrupt or partial files: fall back to a full build
        print(f"Previous index not reusable ({type(exc).__name__}); embedding everything.")
        return {}
    out: Dict[str, np.ndarray] = {}
    for item, vec in zip(metadata, vectors):
        try:
            out[chunk_key(model_name, DocumentChunk.model_validate(item).indexed_text)] = vec
        except Exception:
            continue
    return out


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_vector_database(batch_size: int = 32, full: bool = False) -> Dict[str, int]:
    """Embed `header + text` of every chunk (reusing unchanged vectors) and persist index + metadata + manifest."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunk file not found: {CHUNKS_PATH}. Run ingestion/chunk_data.py first.")

    raw = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunks = [DocumentChunk.model_validate(item) for item in raw]
    if not chunks:
        raise ValueError("No chunks found in all_chunks.json.")

    from retrieval.embeddings import EmbeddingService

    service = EmbeddingService(batch_size=batch_size)
    dim = service.dimension
    texts = [c.indexed_text for c in chunks]
    keys = [chunk_key(service.model_name, t) for t in texts]

    reuse = {} if full else previous_vectors(service.model_name, dim)
    embeddings = np.zeros((len(chunks), dim), dtype=np.float32)
    missing: List[int] = []
    for i, key in enumerate(keys):
        vec = reuse.get(key)
        if vec is None:
            missing.append(i)
        else:
            embeddings[i] = vec
    print(f"{len(chunks)} chunks | reused {len(chunks) - len(missing)} vectors | embedding {len(missing)} "
          f"| device={service.device} | model={service.model_name}")

    if missing:
        # Encode longest-first (less padding = much faster), then put vectors back in place.
        order = sorted(missing, key=lambda i: -len(texts[i]))
        start = time.time()
        vecs = service.encode([texts[i] for i in order], show_progress_bar=len(order) > 200)
        embeddings[order] = vecs
        print(f"Embedded {len(order)} chunks in {time.time() - start:.0f}s")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)  # type: ignore[call-arg]

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    tmp_index = FAISS_INDEX_PATH.with_suffix(FAISS_INDEX_PATH.suffix + ".tmp")
    faiss.write_index(index, str(tmp_index))
    os.replace(tmp_index, FAISS_INDEX_PATH)
    metadata = [c.model_dump() for c in chunks]
    _atomic_write_bytes(METADATA_PATH, pickle.dumps(metadata, protocol=pickle.HIGHEST_PROTOCOL))

    stats = {
        "vectors": int(index.ntotal),
        "reused": len(chunks) - len(missing),
        "embedded": len(missing),
        "documents": len({c.source for c in chunks}),
    }
    manifest = {
        "embedding_model": service.model_name,
        "dimension": int(dim),
        **stats,
        "chunks_sha1": hashlib.sha1(CHUNKS_PATH.read_bytes()).hexdigest(),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunk_max_tokens": settings.chunk_max_tokens,
    }
    # Manifest last: the backend reloads when it changes, by which time the other files are complete.
    _atomic_write_bytes(INDEX_INFO_PATH, json.dumps(manifest, indent=2).encode("utf-8"))

    with_url = sum(1 for c in chunks if c.url)
    print(f"Vector DB ready: {index.ntotal} vectors (dim={dim}), {with_url}/{len(chunks)} chunks with URLs -> {FAISS_INDEX_PATH}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from processed/all_chunks.json.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--full", action="store_true", help="Ignore the previous index and re-embed every chunk.")
    args = parser.parse_args()
    build_vector_database(batch_size=args.batch_size, full=args.full)


if __name__ == "__main__":
    main()
