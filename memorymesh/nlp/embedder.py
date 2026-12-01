"""Lazy-loaded CPU semantic embedder with LRU caching and SQLite similarity search."""

from collections import OrderedDict
from typing import Optional

import numpy as np

from memorymesh.config import (
    CANDIDATE_TOP_K,
    EMBEDDING_MODEL_NAME,
    MIN_CANDIDATE_SIMILARITY,
)
from memorymesh.models import MemoryRecord, decode_embedding, encode_embedding


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity safely between two 1D float vectors."""
    if vec_a.size == 0 or vec_b.size == 0 or vec_a.shape != vec_b.shape:
        return 0.0
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class TextEmbedder:
    """Wrapper around sentence-transformers/all-MiniLM-L6-v2 with lazy loading & caching."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        cache_size: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.cache_size = cache_size
        self._model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from huggingface_hub import snapshot_download
            from sentence_transformers import SentenceTransformer

            try:
                local_dir = snapshot_download(
                    repo_id=self.model_name, local_files_only=True
                )
                self._model = SentenceTransformer(local_dir, device="cpu")
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")

    def embed(self, text: str) -> np.ndarray:
        """Encode a single string to a normalized float32 numpy vector."""
        key = text.strip()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        self._ensure_loaded()
        vec = self._model.encode(
            key,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        self._cache[key] = vec
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vec

    def embed_bytes(self, text: str) -> bytes:
        """Encode text directly to float32 bytes for SQLite BLOB storage."""
        return encode_embedding(self.embed(text))

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Encode multiple strings, reusing cached vectors where available."""
        cleaned = [t.strip() for t in texts]
        missing = [t for t in dict.fromkeys(cleaned) if t not in self._cache]
        if missing:
            self._ensure_loaded()
            encoded = self._model.encode(
                missing,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for text_item, vec in zip(missing, encoded):
                arr = np.asarray(vec, dtype=np.float32)
                self._cache[text_item] = arr
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)

        results: list[np.ndarray] = []
        for t in cleaned:
            self._cache.move_to_end(t)
            results.append(self._cache[t])
        return results

    def rank_memories(
        self,
        query_text: str,
        memories: list[MemoryRecord],
        *,
        top_k: int = CANDIDATE_TOP_K,
        min_similarity: float = MIN_CANDIDATE_SIMILARITY,
    ) -> list[tuple[MemoryRecord, float]]:
        """Rank memories against query_text using stored SQLite embeddings."""
        if not memories:
            return []

        query_vec = self.embed(query_text)
        scored: list[tuple[MemoryRecord, float]] = []
        missing_indices: list[int] = []
        vectors: list[Optional[np.ndarray]] = []

        for idx, mem in enumerate(memories):
            vec = decode_embedding(mem.embedding)
            if vec.size != query_vec.size:
                vectors.append(None)
                missing_indices.append(idx)
            else:
                vectors.append(vec)

        if missing_indices:
            missing_vecs = self.embed_batch(
                [memories[i].canonical_text for i in missing_indices]
            )
            for i, vec in zip(missing_indices, missing_vecs):
                vectors[i] = vec

        for mem, vec in zip(memories, vectors):
            assert vec is not None
            sim = cosine_similarity(query_vec, vec)
            if sim >= min_similarity:
                scored.append((mem, sim))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
