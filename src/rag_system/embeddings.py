from __future__ import annotations

import hashlib
import math
from typing import Protocol

from rag_system.config import EmbeddingSettings


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Missing dependency sentence-transformers. Run: pip install -e .") from exc

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """Small deterministic embedder for tests and dependency-light smoke runs."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.model_name = f"hashing-{dimension}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = [token for token in _tokenize(text) if token]
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def build_embedder(settings: EmbeddingSettings) -> Embedder:
    if settings.provider == "hash":
        return HashingEmbedder()
    if settings.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(settings.model, settings.batch_size)
    raise ValueError(f"Unsupported embedding provider: {settings.provider}")


def _tokenize(text: str) -> list[str]:
    normalized = text.lower().strip()
    if " " in normalized:
        return normalized.split()
    return list(normalized)
