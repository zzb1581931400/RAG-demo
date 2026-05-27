from rag_system.chunking import split_documents
from rag_system.documents import SourceDocument


def test_split_documents_preserves_metadata_and_limits_size():
    text = "第一段。" * 120
    doc = SourceDocument(text=text, metadata={"doc_id": "demo", "filename": "demo.md"})

    chunks = split_documents([doc], chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    assert chunks[0].metadata["chunk_id"] == "demo::chunk-0"
    assert chunks[0].metadata["chunk_count"] == len(chunks)


def test_split_documents_ignores_empty_text():
    doc = SourceDocument(text=" \n\n ", metadata={"doc_id": "empty"})

    assert split_documents([doc]) == []

