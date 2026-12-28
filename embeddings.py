"""Embedding generation module using Sentence Transformers.

Converts document chunks and user queries into L2-normalized float32 vectors
suitable for cosine similarity search in FAISS.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingGenerator:
    """Wrapper around a SentenceTransformer model for chunk and query embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load the SentenceTransformer model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def is_loaded(self) -> bool:
        """Return True if the model has already been loaded into memory."""
        return self._model is not None

    def get_embedding_dimension(self) -> int:
        """Return the output vector dimension of the loaded embedding model."""
        return int(self.model.get_sentence_embedding_dimension())

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a sequence of document chunk texts into normalized float32 vectors."""
        if not texts:
            dim = self.get_embedding_dimension()
            return np.empty((0, dim), dtype=np.float32)

        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single user question into a normalized (1, dim) float32 array."""
        query = (query or "").strip()
        if not query:
            raise ValueError("Query text cannot be empty.")

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding, dtype=np.float32)


def format_embeddings_for_faiss(embeddings: np.ndarray) -> np.ndarray:
    """Ensure embeddings are contiguous float32 2D arrays and L2-normalized."""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def list_recommended_models() -> List[str]:
    """Return lightweight CPU-friendly Sentence Transformer models."""
    return [
        "all-MiniLM-L6-v2",
        "all-MiniLM-L12-v2",
        "BAAI/bge-small-en-v1.5",
    ]
