from pathlib import Path

import pytest

from rag_system.documents import load_documents


def test_load_markdown_and_text_documents(tmp_path: Path):
    (tmp_path / "note.md").write_text("# 标题\n\nRAG 是检索增强生成。", encoding="utf-8")
    (tmp_path / "plain.txt").write_text("向量检索用于召回相关片段。", encoding="utf-8")

    docs = load_documents(tmp_path)

    assert len(docs) == 2
    assert {doc.metadata["filename"] for doc in docs} == {"note.md", "plain.txt"}
    assert all(doc.metadata["source"] for doc in docs)
    assert any("RAG" in doc.text for doc in docs)


def test_load_docx_document_when_dependency_available(tmp_path: Path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "demo.docx"
    document = docx.Document()
    document.add_paragraph("docx 资料也应该可以进入知识库。")
    document.save(path)

    docs = load_documents(tmp_path)

    assert len(docs) == 1
    assert docs[0].metadata["filename"] == "demo.docx"
    assert "docx 资料" in docs[0].text


def test_load_pdf_document_when_dependency_available(tmp_path: Path):
    pypdf = pytest.importorskip("pypdf")
    path = tmp_path / "demo.pdf"
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as f:
        writer.write(f)

    docs = load_documents(tmp_path)

    assert docs == []

