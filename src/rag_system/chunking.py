from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from rag_system.documents import SourceDocument


@dataclass(frozen=True)
class TextChunk:
    text: str
    metadata: dict[str, Any]


def split_documents(
    documents: Iterable[SourceDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[TextChunk] = []
    for doc in documents:
        text = _normalize_text(doc.text)
        if not text:
            continue
        doc_chunks = _split_text(text, chunk_size, chunk_overlap)
        for index, chunk_text in enumerate(doc_chunks):
            chunk_id = f"{doc.metadata.get('doc_id', doc.metadata.get('filename', 'doc'))}::chunk-{index}"
            metadata = {
                **doc.metadata,
                "chunk_id": chunk_id,
                "chunk_index": index,
                "chunk_count": len(doc_chunks),
            }
            chunks.append(TextChunk(text=chunk_text, metadata=metadata))
    return chunks


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    min_boundary = max(1, int(chunk_size * 0.45))
    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = hard_end
        if hard_end < len(text):
            end = _find_boundary(text, start + min_boundary, hard_end) or hard_end
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(0, end - chunk_overlap)
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def _find_boundary(text: str, start: int, end: int) -> int | None:
    candidates = [
        text.rfind("\n\n", start, end),
        text.rfind("\n", start, end),
        text.rfind("。", start, end),
        text.rfind("！", start, end),
        text.rfind("？", start, end),
        text.rfind(".", start, end),
        text.rfind(" ", start, end),
    ]
    best = max(candidates)
    if best <= start:
        return None
    return best + 1

