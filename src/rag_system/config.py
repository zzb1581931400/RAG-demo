from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from rag_system.io_utils import load_dotenv, project_path, read_yaml
from rag_system.paths import CONFIG_DIR, PROJECT_ROOT


@dataclass(frozen=True)
class DocumentSettings:
    source_dir: Path
    supported_extensions: tuple[str, ...]


@dataclass(frozen=True)
class ChunkSettings:
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    batch_size: int


@dataclass(frozen=True)
class VectorStoreSettings:
    provider: str
    persist_dir: Path
    collection_name: str


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    display_name: str
    base_url: str
    api_key_env: str
    api_key: str | None
    model: str
    timeout: float
    temperature: float
    max_tokens: int
    max_tokens_param: str

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class WebSettings:
    host: str
    port: int


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    documents: DocumentSettings
    chunking: ChunkSettings
    embedding: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    llm: LLMSettings
    web: WebSettings


def load_settings(config_path: Path | None = None) -> AppSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    path = config_path or CONFIG_DIR / "settings.yaml"
    raw = read_yaml(path)

    documents = raw.get("documents", {})
    chunking = raw.get("chunking", {})
    embedding = raw.get("embedding", {})
    vector_store = raw.get("vector_store", {})
    retrieval = raw.get("retrieval", {})
    llm = raw.get("llm", {})
    web = raw.get("web", {})

    source_dir = project_path(documents.get("source_dir", "data/raw"), PROJECT_ROOT)
    persist_dir = project_path(vector_store.get("persist_dir", "storage/chroma"), PROJECT_ROOT)

    base_url = os.getenv(llm.get("base_url_env", ""), llm.get("base_url", ""))
    model = os.getenv(llm.get("model_env", ""), llm.get("model", ""))
    api_key_env = llm.get("api_key_env", "XIAOMI_API_KEY")
    api_key = os.getenv(api_key_env, "") or None

    embedding_provider = os.getenv("RAG_EMBEDDING_PROVIDER", embedding.get("provider", "sentence_transformers"))

    return AppSettings(
        project_root=PROJECT_ROOT,
        documents=DocumentSettings(
            source_dir=source_dir,
            supported_extensions=tuple(documents.get("supported_extensions", [".md", ".txt", ".pdf", ".docx"])),
        ),
        chunking=ChunkSettings(
            chunk_size=int(chunking.get("chunk_size", 800)),
            chunk_overlap=int(chunking.get("chunk_overlap", 120)),
        ),
        embedding=EmbeddingSettings(
            provider=embedding_provider,
            model=str(embedding.get("model", "BAAI/bge-small-zh-v1.5")),
            batch_size=int(embedding.get("batch_size", 32)),
        ),
        vector_store=VectorStoreSettings(
            provider=str(vector_store.get("provider", "chroma")),
            persist_dir=persist_dir,
            collection_name=str(vector_store.get("collection_name", "rag_documents")),
        ),
        retrieval=RetrievalSettings(top_k=int(retrieval.get("top_k", 5))),
        llm=LLMSettings(
            provider=str(llm.get("provider", "mimo")),
            display_name=str(llm.get("display_name", "Xiaomi MiMo")),
            base_url=str(base_url).rstrip("/"),
            api_key_env=api_key_env,
            api_key=api_key,
            model=str(model),
            timeout=float(llm.get("timeout", 60)),
            temperature=float(llm.get("temperature", 0)),
            max_tokens=int(llm.get("max_tokens", 1024)),
            max_tokens_param=str(llm.get("max_tokens_param", "max_tokens")),
        ),
        web=WebSettings(
            host=str(web.get("host", "127.0.0.1")),
            port=int(web.get("port", 8010)),
        ),
    )

