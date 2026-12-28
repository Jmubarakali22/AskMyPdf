"""FAISS vector database module for storing and retrieving PDF chunk embeddings.

Persists:
  - vector_database/faiss.index   (FAISS IndexFlatIP over L2-normalized vectors)
  - vector_database/metadata.json (chunk text, page refs, and indexed PDF registry)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import faiss
import numpy as np

from embeddings import format_embeddings_for_faiss

VECTOR_DB_DIR = Path("vector_database")
INDEX_FILENAME = "faiss.index"
METADATA_FILENAME = "metadata.json"


class FAISSVectorStore:
    """Persistent FAISS vector store supporting multiple PDFs and source filtering."""

    def __init__(self, db_dir: Path = VECTOR_DB_DIR) -> None:
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.db_dir / INDEX_FILENAME
        self.metadata_path = self.db_dir / METADATA_FILENAME

        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict] = []
        self.documents: Dict[str, Dict] = {}
        self.embedding_dim: Optional[int] = None
        self._last_loaded_mtime: float = 0.0

        self.load()

    def sync_from_disk(self) -> None:
        """Reload the store if another tab/session modified metadata.json on disk."""
        current_mtime = self.metadata_path.stat().st_mtime if self.metadata_path.exists() else 0.0
        if current_mtime != self._last_loaded_mtime:
            self.load()

    def load(self) -> None:
        """Load the FAISS index and metadata from disk if available."""
        if not (self.index_path.exists() and self.metadata_path.exists()):
            self._reset_memory()
            self._last_loaded_mtime = 0.0
            return

        try:
            loaded_index = faiss.read_index(str(self.index_path))
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            chunks = payload.get("chunks", [])
            documents = payload.get("documents", {})

            if loaded_index.ntotal != len(chunks):
                # Corrupt or out-of-sync store: reset cleanly instead of misaligning refs.
                self._reset_memory()
                return

            self.index = loaded_index
            self.chunks = chunks
            self.documents = documents
            self.embedding_dim = int(loaded_index.d)
            self._last_loaded_mtime = self.metadata_path.stat().st_mtime
        except Exception:
            self._reset_memory()

    def _reset_memory(self) -> None:
        self.index = None
        self.chunks = []
        self.documents = {}
        self.embedding_dim = None

    def save(self) -> None:
        """Persist the current FAISS index and metadata JSON to disk."""
        self.db_dir.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        elif self.index_path.exists():
            self.index_path.unlink()

        payload = {
            "embedding_dim": self.embedding_dim,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "documents": self.documents,
            "chunks": self.chunks,
        }
        self.metadata_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._last_loaded_mtime = self.metadata_path.stat().st_mtime

    def has_document_hash(self, doc_hash: str) -> Optional[str]:
        """Return the indexed source name if a document with this hash already exists."""
        for source_name, meta in self.documents.items():
            if meta.get("doc_hash") == doc_hash:
                return source_name
        return None

    def list_documents(self) -> List[Dict]:
        """Return metadata records for all indexed documents."""
        return sorted(
            self.documents.values(),
            key=lambda item: item.get("indexed_at", ""),
            reverse=True,
        )

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed text chunks."""
        return len(self.chunks)

    def add_documents(
        self,
        chunks: Sequence[Dict],
        embeddings: np.ndarray,
        doc_info: Dict,
    ) -> int:
        """Add chunks and normalized embeddings for one PDF document to the store."""
        if len(chunks) == 0:
            return 0

        vectors = format_embeddings_for_faiss(embeddings)
        if vectors.shape[0] != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks.")

        self.sync_from_disk()
        source_name = doc_info["source"]
        doc_hash = doc_info.get("doc_hash")

        # Prevent duplicate vectors if the same file was already indexed (e.g. double-click / another tab).
        if source_name in self.documents or (
            doc_hash and any(c.get("doc_hash") == doc_hash for c in self.chunks)
        ):
            self._remove_matching_chunks(source_name=source_name, doc_hash=doc_hash)

        dim = int(vectors.shape[1])
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
            self.embedding_dim = dim
        elif self.embedding_dim != dim:
            raise ValueError(
                f"Embedding dimension mismatch: store expects {self.embedding_dim}, "
                f"but received {dim}. Clear the vector database before switching embedding models."
            )

        self.index.add(vectors)
        self.chunks.extend(chunks)

        record = dict(doc_info)
        record["indexed_at"] = datetime.now().isoformat(timespec="seconds")
        self.documents[source_name] = record

        self.save()
        return len(chunks)

    def _remove_matching_chunks(
        self,
        source_name: Optional[str] = None,
        doc_hash: Optional[str] = None,
    ) -> None:
        """Rebuild FAISS index excluding chunks matching source_name or doc_hash."""
        keep_indices = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if not (
                (source_name and chunk.get("source") == source_name)
                or (doc_hash and chunk.get("doc_hash") == doc_hash)
            )
        ]
        if not keep_indices or self.index is None:
            self._reset_memory()
            return

        retained_vectors = np.vstack(
            [self.index.reconstruct(idx) for idx in keep_indices]
        ).astype(np.float32)
        retained_chunks = [self.chunks[idx] for idx in keep_indices]

        new_index = faiss.IndexFlatIP(retained_vectors.shape[1])
        new_index.add(np.ascontiguousarray(retained_vectors))
        self.index = new_index
        self.chunks = retained_chunks
        self.embedding_dim = int(retained_vectors.shape[1])
        if source_name:
            self.documents.pop(source_name, None)

    def remove_document(self, source_name: str) -> bool:
        """Remove a document and its vectors from FAISS by rebuilding from remaining vectors."""
        if source_name not in self.documents:
            return False

        keep_indices = [
            idx for idx, chunk in enumerate(self.chunks) if chunk.get("source") != source_name
        ]

        if not keep_indices or self.index is None:
            self.clear()
            return True

        # Reconstruct vectors for retained chunks from IndexFlatIP.
        retained_vectors = np.vstack(
            [self.index.reconstruct(idx) for idx in keep_indices]
        ).astype(np.float32)
        retained_chunks = [self.chunks[idx] for idx in keep_indices]

        new_index = faiss.IndexFlatIP(retained_vectors.shape[1])
        new_index.add(np.ascontiguousarray(retained_vectors))

        self.index = new_index
        self.chunks = retained_chunks
        self.embedding_dim = int(retained_vectors.shape[1])
        self.documents.pop(source_name, None)

        self.save()
        return True

    def clear(self) -> None:
        """Delete all vectors, chunks, and document metadata."""
        self._reset_memory()
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()
        self._last_loaded_mtime = 0.0

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        selected_sources: Optional[Sequence[str]] = None,
        min_score: float = 0.0,
    ) -> List[Dict]:
        """Search FAISS for the most semantically similar document chunks.

        Args:
            query_embedding: Normalized query vector of shape (1, dim) or (dim,).
            top_k: Maximum number of chunks to return.
            selected_sources: Optional whitelist of PDF filenames to restrict retrieval.
            min_score: Minimum cosine similarity score threshold.

        Returns:
            List of chunk dicts augmented with `score` (float).
        """
        if self.index is None or self.index.ntotal == 0 or top_k <= 0:
            return []

        vector = format_embeddings_for_faiss(query_embedding)
        if self.embedding_dim is not None and vector.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension ({vector.shape[1]}) does not match "
                f"vector store dimension ({self.embedding_dim})."
            )

        source_filter = set(selected_sources) if selected_sources else None
        # When filtering by source, search all vectors so top_k comes from allowed PDFs.
        search_k = self.index.ntotal if source_filter else min(top_k, self.index.ntotal)

        scores, indices = self.index.search(vector, search_k)
        results: List[Dict] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            numeric_score = float(score)
            if numeric_score < min_score:
                continue

            chunk = self.chunks[idx]
            if source_filter is not None and chunk.get("source") not in source_filter:
                continue

            result = dict(chunk)
            result["score"] = numeric_score
            results.append(result)

            if len(results) >= top_k:
                break

        return results
