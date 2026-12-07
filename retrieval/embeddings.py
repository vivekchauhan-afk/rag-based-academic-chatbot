"""Embedding service for semantic vector search (bge-m3 by default, fp16 on CUDA)."""

from typing import Optional, Sequence, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from config import load_hf_model, resolve_device, settings


class EmbeddingService:
    """Encodes text into L2-normalized float32 vectors for FAISS inner-product search."""

    def __init__(
        self,
        model_name: str = settings.embedding_model,
        device: Optional[str] = None,
        batch_size: int = 32,
        max_seq_length: int = settings.embedding_max_seq_length,
        use_fp16: bool = settings.use_fp16,
    ):
        self.model_name = model_name
        self.device = device or resolve_device()
        self.batch_size = batch_size
        self.model = load_hf_model(SentenceTransformer, model_name, device=self.device)
        self.model.max_seq_length = max_seq_length
        if use_fp16 and self.device.startswith("cuda"):
            self.model.half()

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension() or 0)

    def encode(self, texts: Union[str, Sequence[str]], show_progress_bar: bool = False) -> np.ndarray:
        """Encode one or more strings into an L2-normalized float32 matrix."""
        text_list = [texts] if isinstance(texts, str) else list(texts)
        if not text_list:
            return np.empty((0, self.dimension), dtype=np.float32)
        embeddings = self.model.encode(
            text_list,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def encode_normalized(self, texts: Union[str, Sequence[str]]) -> np.ndarray:
        """Backward-compatible alias: embeddings are always normalized."""
        return self.encode(texts)
