from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class SourceDocument:
    text: str
    metadata: dict[str, Any]


class DocumentLoadError(RuntimeError):
    pass


def load_documents(
    source_dir: Path,
    supported_extensions: Iterable[str] = (".md", ".markdown", ".txt", ".pdf", ".docx"),
) -> list[SourceDocument]:
    if not source_dir.exists():
        raise DocumentLoadError(f"资料目录不存在: {source_dir}")
    if not source_dir.is_dir():
        raise DocumentLoadError(f"资料路径不是目录: {source_dir}")

    supported = {ext.lower() for ext in supported_extensions}
    docs: list[SourceDocument] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in supported:
            continue
        docs.extend(load_document(path, source_dir))
    return [doc for doc in docs if doc.text.strip()]


def load_document(path: Path, root: Path | None = None) -> list[SourceDocument]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return [_make_document(path, _read_text(path), root)]
    if suffix == ".pdf":
        return _load_pdf(path, root)
    if suffix == ".docx":
        return [_make_document(path, _read_docx(path), root)]
    raise DocumentLoadError(f"不支持的文件类型: {path}")


def _make_document(path: Path, text: str, root: Path | None, extra: dict[str, Any] | None = None) -> SourceDocument:
    root = root or path.parent
    try:
        rel_path = str(path.relative_to(root))
    except ValueError:
        rel_path = path.name
    metadata: dict[str, Any] = {
        "source": str(path),
        "relative_path": rel_path,
        "filename": path.name,
        "extension": path.suffix.lower(),
        "doc_id": rel_path,
    }
    if extra:
        metadata.update(extra)
    return SourceDocument(text=text.strip(), metadata=metadata)


def _read_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError(f"无法识别文本编码: {path}")


def _load_pdf(path: Path, root: Path | None) -> list[SourceDocument]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("读取 PDF 需要安装 pypdf: pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"PDF 读取失败: {path}: {exc}") from exc

    docs: list[SourceDocument] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(_make_document(path, text, root, {"page": idx, "doc_id": f"{path.name}#page={idx}"}))
    return docs


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentLoadError("读取 docx 需要安装 python-docx: pip install python-docx") from exc

    try:
        document = Document(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"docx 读取失败: {path}: {exc}") from exc

    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)

