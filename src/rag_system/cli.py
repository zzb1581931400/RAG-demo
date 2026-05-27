from __future__ import annotations

import importlib.util
import platform
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_system.config import load_settings
from rag_system.rag import RAGError, build_pipeline

app = typer.Typer(help="RAG System CLI: ingest documents, ask questions, and run the Web UI.")
console = Console()


@app.command()
def doctor() -> None:
    """Check runtime, dependencies, API key, and local index status."""
    settings = load_settings()
    table = Table(title="RAG System Doctor")
    table.add_column("Item")
    table.add_column("Status")
    table.add_column("Detail")

    table.add_row("Python", "OK", platform.python_version())
    for module_name, package_name in [
        ("typer", "typer"),
        ("rich", "rich"),
        ("fastapi", "fastapi"),
        ("httpx", "httpx"),
        ("yaml", "PyYAML"),
        ("chromadb", "chromadb"),
        ("sentence_transformers", "sentence-transformers"),
        ("pypdf", "pypdf"),
        ("docx", "python-docx"),
    ]:
        installed = importlib.util.find_spec(module_name) is not None
        table.add_row(package_name, "OK" if installed else "MISSING", module_name)

    table.add_row(
        settings.llm.api_key_env,
        "OK" if settings.llm.has_credentials else "MISSING",
        "configured" if settings.llm.has_credentials else "copy .env.example to .env and fill the key",
    )
    table.add_row("Embedding model", "CONFIG", settings.embedding.model)
    table.add_row("Data dir", "OK" if settings.documents.source_dir.exists() else "MISSING", str(settings.documents.source_dir))
    table.add_row("Chroma dir", "OK" if settings.vector_store.persist_dir.exists() else "NOT CREATED", str(settings.vector_store.persist_dir))

    try:
        pipeline = build_pipeline(fake_llm=True)
        table.add_row("Index chunks", "OK", str(pipeline.vector_store.count()))
    except Exception as exc:
        table.add_row("Index chunks", "SKIPPED", str(exc))

    console.print(table)


@app.command()
def ingest(
    source: Optional[Path] = typer.Option(None, "--source", "-s", help="Directory containing .md/.txt/.pdf/.docx files."),
    reset: bool = typer.Option(False, "--reset/--append", help="Reset existing Chroma collection before ingesting."),
) -> None:
    """Build or update the vector index."""
    try:
        pipeline = build_pipeline(fake_llm=True)
        stats = pipeline.ingest(source_dir=source, reset=reset)
    except RAGError as exc:
        raise typer.Exit(code=_error(str(exc))) from exc
    except Exception as exc:
        raise typer.Exit(code=_error(str(exc))) from exc

    console.print(Panel.fit("索引构建完成", style="green"))
    console.print(f"资料目录: {stats.source_dir}")
    console.print(f"文档数: {stats.document_count}")
    console.print(f"Chunk 数: {stats.chunk_count}")
    console.print(f"知识库总 Chunk 数: {stats.collection_count}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask the knowledge base."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of retrieved chunks."),
    fake_llm: bool = typer.Option(False, "--fake-llm", help="Use the deterministic fake LLM for smoke tests."),
) -> None:
    """Ask a question with retrieval-grounded generation."""
    try:
        pipeline = build_pipeline(fake_llm=fake_llm)
        result = pipeline.ask(question, top_k=top_k)
    except RAGError as exc:
        raise typer.Exit(code=_error(str(exc))) from exc
    except Exception as exc:
        raise typer.Exit(code=_error(str(exc))) from exc

    console.print(Panel(result.answer, title=f"{result.provider}/{result.model}", subtitle=f"{result.latency_ms:.0f} ms"))
    if result.sources:
        table = Table(title="Sources")
        table.add_column("ID")
        table.add_column("File")
        table.add_column("Score")
        table.add_column("Preview")
        for source in result.sources:
            page = f" p.{source.page}" if source.page else ""
            table.add_row(source.citation_id, source.filename + page, f"{source.score:.4f}", source.preview)
        console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind."),
    port: int = typer.Option(8010, "--port", help="Port to bind."),
) -> None:
    """Start the Web UI."""
    try:
        import uvicorn
    except ImportError as exc:
        raise typer.Exit(code=_error(f"Missing dependency uvicorn: {exc}")) from exc

    console.print(f"Starting Web UI: http://{host}:{port}/")
    uvicorn.run("rag_system.web.app:app", host=host, port=port, reload=False)


def _error(message: str) -> int:
    console.print(f"[red]ERROR[/red] {message}")
    return 1
