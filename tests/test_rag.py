from pathlib import Path

from rag_system.config import (
    AppSettings,
    ChunkSettings,
    DocumentSettings,
    EmbeddingSettings,
    LLMSettings,
    RetrievalSettings,
    VectorStoreSettings,
    WebSettings,
)
from rag_system.embeddings import HashingEmbedder
from rag_system.llm import FakeLLMClient
from rag_system.rag import RAGPipeline, build_messages
from rag_system.vector_store import InMemoryVectorStore, SearchResult


def test_rag_pipeline_ingest_and_ask_with_fake_llm(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "rag.md").write_text("RAG 包含文档加载、切分、检索和生成四个步骤。", encoding="utf-8")
    pipeline = RAGPipeline(
        settings=_settings(tmp_path, raw),
        embedder=HashingEmbedder(),
        vector_store=InMemoryVectorStore(),
        llm=FakeLLMClient(),
    )

    stats = pipeline.ingest(reset=True)
    result = pipeline.ask("RAG 包含哪些步骤？", top_k=1)

    assert stats.document_count == 1
    assert stats.chunk_count == 1
    assert result.provider == "fake"
    assert result.sources[0].filename == "rag.md"
    assert "来源1" in result.answer


def test_build_messages_contains_question_context_and_rules():
    hits = [
        SearchResult(
            text="资料内容",
            metadata={"filename": "a.md", "chunk_id": "a::chunk-0"},
            score=0.9,
        )
    ]

    messages = build_messages("测试问题", hits)

    assert messages[0]["role"] == "system"
    assert "测试问题" in messages[1]["content"]
    assert "[来源1]" in messages[1]["content"]
    assert "不要编造" in messages[1]["content"]


def _settings(tmp_path: Path, raw: Path) -> AppSettings:
    return AppSettings(
        project_root=tmp_path,
        documents=DocumentSettings(source_dir=raw, supported_extensions=(".md", ".txt", ".pdf", ".docx")),
        chunking=ChunkSettings(chunk_size=800, chunk_overlap=120),
        embedding=EmbeddingSettings(provider="hash", model="hash", batch_size=32),
        vector_store=VectorStoreSettings(provider="memory", persist_dir=tmp_path / "chroma", collection_name="test"),
        retrieval=RetrievalSettings(top_k=5),
        llm=LLMSettings(
            provider="fake",
            display_name="Fake",
            base_url="",
            api_key_env="FAKE",
            api_key="fake",
            model="fake",
            timeout=1,
            temperature=0,
            max_tokens=128,
            max_tokens_param="max_tokens",
        ),
        web=WebSettings(host="127.0.0.1", port=8010),
    )

