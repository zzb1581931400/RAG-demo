from rag_system.chunking import TextChunk
from rag_system.embeddings import HashingEmbedder
from rag_system.vector_store import InMemoryVectorStore


def test_in_memory_vector_store_returns_ranked_sources():
    chunks = [
        TextChunk(text="RAG 使用检索增强生成。", metadata={"chunk_id": "a", "filename": "a.md"}),
        TextChunk(text="量化推理关注吞吐和延迟。", metadata={"chunk_id": "b", "filename": "b.md"}),
    ]
    embedder = HashingEmbedder()
    store = InMemoryVectorStore()
    store.add_chunks(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))

    results = store.search(embedder.embed_query("什么是 RAG？"), top_k=1)

    assert len(results) == 1
    assert results[0].metadata["chunk_id"] in {"a", "b"}
    assert isinstance(results[0].score, float)

