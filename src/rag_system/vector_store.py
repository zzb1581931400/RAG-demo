from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from rag_system.chunking import TextChunk
from rag_system.config import VectorStoreSettings


@dataclass(frozen=True)
class SearchResult:
    text: str
    metadata: dict[str, Any]
    score: float


class VectorStore:
    def reset(self) -> None:
        raise NotImplementedError

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        raise NotImplementedError

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    def __init__(self, persist_dir: Path, collection_name: str):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Missing dependency chromadb. Run: pip install -e .") from exc

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            return
        ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [_sanitize_metadata(chunk.metadata) for chunk in chunks]
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        if top_k <= 0 or self.count() == 0:
            return []
        raw = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        documents = raw.get("documents", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        results: list[SearchResult] = []
        for text, metadata, distance in zip(documents, metadatas, distances, strict=False):
            score = 1.0 / (1.0 + float(distance))
            results.append(SearchResult(text=text, metadata=dict(metadata or {}), score=score))
        return results

    def count(self) -> int:
        return int(self.collection.count())


class InMemoryVectorStore(VectorStore):
    def __init__(self):
        self._items: list[tuple[TextChunk, list[float]]] = []

    def reset(self) -> None:
        self._items = []

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self._items.extend(zip(chunks, embeddings, strict=True))

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        scored = []
        for chunk, embedding in self._items:
            scored.append((cosine_similarity(query_embedding, embedding), chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchResult(text=chunk.text, metadata=dict(chunk.metadata), score=score)
            for score, chunk in scored[:top_k]
        ]

    def count(self) -> int:
        return len(self._items)


def build_vector_store(settings: VectorStoreSettings) -> VectorStore:
    if settings.provider == "chroma":
        return ChromaVectorStore(settings.persist_dir, settings.collection_name)
    if settings.provider == "memory":
        return InMemoryVectorStore()
    raise ValueError(f"Unsupported vector store provider: {settings.provider}")


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left_values = list(left)
    right_values = list(right)
    dot = sum(a * b for a, b in zip(left_values, right_values, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    clean: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean
