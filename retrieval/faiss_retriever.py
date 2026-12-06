"""FAISS semantic vector retriever with an index/model consistency check."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import faiss

from config import INDEX_INFO_PATH


class IndexMismatchError(RuntimeError):
    """Raised when the persisted index was built with a different embedding model."""


class FAISSRetriever:
    """Loads a persisted FAISS index and performs dense cosine-similarity search."""

    def __init__(
        self,
        index_path: Union[str, Path],
        metadata_path: Union[str, Path],
        embedding_service,
        metadata: List[Dict[str, Any]] | None = None,
        info_path: Union[str, Path] = INDEX_INFO_PATH,
    ):
        self.index = faiss.read_index(str(index_path))
        if metadata is not None:
            self.metadata = metadata
        else:
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
        self.embedding_service = embedding_service
        self._check_consistency(Path(info_path))

    def _check_consistency(self, info_path: Path) -> None:
        if self.index.ntotal != len(self.metadata):
            raise IndexMismatchError(
                f"Index has {self.index.ntotal} vectors but metadata has {len(self.metadata)} chunks; rebuild the index."
            )
        model_name = getattr(self.embedding_service, "model_name", None)
        if info_path.exists() and model_name:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            built_with = info.get("embedding_model")
            if built_with and built_with != model_name:
                raise IndexMismatchError(
                    f"Index was built with '{built_with}' but EMBEDDING_MODEL is '{model_name}'. "
                    "Rebuild with `build_vector_db.py` or change the setting back."
                )
        dim = getattr(self.embedding_service, "dimension", None)
        if dim and dim != self.index.d:
            raise IndexMismatchError(f"Embedding dimension {dim} != index dimension {self.index.d}; rebuild the index.")

    def search_with_scores(self, query: str, top_k: int = 30) -> List[Tuple[int, float]]:
        """Return `(chunk_index, cosine_similarity)` pairs, best first."""
        if not query or self.index.ntotal == 0:
            return []
        query_vector = self.embedding_service.encode(query)
        if query_vector.size == 0:
            return []
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if 0 <= idx < len(self.metadata)
        ]

    def search(self, query: str, top_k: int = 30) -> List[int]:
        """Return the most semantically similar chunk indices, best first."""
        return [idx for idx, _ in self.search_with_scores(query, top_k)]
