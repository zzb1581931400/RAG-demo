from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rag_system.chunking import TextChunk, split_documents
from rag_system.config import AppSettings, load_settings
from rag_system.documents import load_documents
from rag_system.embeddings import Embedder, build_embedder
from rag_system.llm import LLMClient, build_llm
from rag_system.vector_store import SearchResult, VectorStore, build_vector_store


class RAGError(RuntimeError):
    pass


@dataclass(frozen=True)
class IngestStats:
    source_dir: str
    document_count: int
    chunk_count: int
    collection_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerSource:
    citation_id: str
    filename: str
    source: str
    chunk_id: str
    score: float
    preview: str
    page: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[AnswerSource]
    provider: str
    model: str
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "provider": self.provider,
            "model": self.model,
            "latency_ms": self.latency_ms,
        }


class RAGPipeline:
    def __init__(
        self,
        settings: AppSettings,
        embedder: Embedder,
        vector_store: VectorStore,
        llm: LLMClient,
    ):
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm

    def ingest(self, source_dir: Path | None = None, reset: bool = False) -> IngestStats:
        source = source_dir or self.settings.documents.source_dir
        documents = load_documents(source, self.settings.documents.supported_extensions)
        if not documents:
            raise RAGError(f"资料目录中没有可索引内容: {source}")

        chunks = split_documents(
            documents,
            chunk_size=self.settings.chunking.chunk_size,
            chunk_overlap=self.settings.chunking.chunk_overlap,
        )
        if not chunks:
            raise RAGError(f"资料目录中没有有效文本内容: {source}")

        if reset:
            self.vector_store.reset()
        embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add_chunks(chunks, embeddings)
        return IngestStats(
            source_dir=str(source),
            document_count=len(documents),
            chunk_count=len(chunks),
            collection_count=self.vector_store.count(),
        )

    def ask(self, question: str, top_k: int | None = None) -> AnswerResult:
        question = question.strip()
        if not question:
            raise RAGError("问题不能为空")
        if self.vector_store.count() == 0:
            raise RAGError("知识库索引为空。请先运行: rag-system ingest --reset")

        k = top_k or self.settings.retrieval.top_k
        query_embedding = self.embedder.embed_query(question)
        hits = self.vector_store.search(query_embedding, k)
        if not hits:
            raise RAGError("没有检索到相关资料，请检查知识库内容或换一种问法")

        messages = build_messages(question, hits)
        response = self.llm.generate(messages)
        if response.error:
            raise RAGError(response.error)

        return AnswerResult(
            answer=response.content.strip(),
            sources=[_to_answer_source(index, hit) for index, hit in enumerate(hits, start=1)],
            provider=response.provider,
            model=response.model,
            latency_ms=response.latency_ms,
        )


def build_pipeline(fake_llm: bool = False) -> RAGPipeline:
    settings = load_settings()
    fake = fake_llm or __import__("os").environ.get("RAG_LLM_PROVIDER") == "fake"
    embedder = build_embedder(settings.embedding)
    vector_store = build_vector_store(settings.vector_store)
    llm = build_llm(settings.llm, fake=fake)
    return RAGPipeline(settings=settings, embedder=embedder, vector_store=vector_store, llm=llm)


def build_messages(question: str, hits: list[SearchResult]) -> list[dict[str, str]]:
    context_blocks = []
    for index, hit in enumerate(hits, start=1):
        filename = hit.metadata.get("filename", "unknown")
        page = hit.metadata.get("page")
        page_text = f"，页码: {page}" if page else ""
        context_blocks.append(
            f"[来源{index}] 文件: {filename}{page_text}\n"
            f"chunk_id: {hit.metadata.get('chunk_id', '')}\n"
            f"相关度: {hit.score:.4f}\n"
            f"内容:\n{hit.text}"
        )
    context = "\n\n".join(context_blocks)
    system = (
        "你是一个严谨的中文 RAG 问答助手。"
        "只能基于提供的检索资料回答问题；如果资料不足，必须明确说明资料中没有足够信息。"
        "回答要清晰、简洁，并在关键结论后标注来源编号，例如 [来源1]。"
    )
    user = (
        f"问题：{question}\n\n"
        f"检索资料：\n{context}\n\n"
        "回答要求：\n"
        "1. 优先直接回答问题。\n"
        "2. 不要编造检索资料之外的信息。\n"
        "3. 如果多个来源互相补充，合并总结并列出来源编号。\n"
        "4. 如果资料不足，回答“资料中没有足够信息”。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _to_answer_source(index: int, hit: SearchResult) -> AnswerSource:
    text = " ".join(hit.text.split())
    preview = text[:180] + ("..." if len(text) > 180 else "")
    page = hit.metadata.get("page")
    return AnswerSource(
        citation_id=f"来源{index}",
        filename=str(hit.metadata.get("filename", "unknown")),
        source=str(hit.metadata.get("source", "")),
        chunk_id=str(hit.metadata.get("chunk_id", "")),
        score=float(hit.score),
        preview=preview,
        page=int(page) if isinstance(page, int) else None,
    )

