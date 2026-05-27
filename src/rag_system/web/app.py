from __future__ import annotations

import inspect
from functools import lru_cache
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from rag_system.config import load_settings
from rag_system.rag import RAGError, RAGPipeline, build_pipeline
from rag_system.paths import WEB_DIR


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class IngestRequest(BaseModel):
    source_dir: str | None = None
    reset: bool = True


def create_app(pipeline_factory: Callable[[], RAGPipeline] | None = None) -> FastAPI:
    app = FastAPI(title="RAG System", version="0.1.0")
    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")

    def get_pipeline() -> RAGPipeline:
        if pipeline_factory is not None:
            return pipeline_factory()
        return _cached_pipeline()

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return _template_response(templates, request, "index.html")

    @app.get("/api/health")
    def health():
        settings = load_settings()
        payload = {
            "project_root": str(settings.project_root),
            "data_dir": str(settings.documents.source_dir),
            "vector_store": settings.vector_store.provider,
            "collection": settings.vector_store.collection_name,
            "embedding_model": settings.embedding.model,
            "llm_provider": settings.llm.provider,
            "llm_model": settings.llm.model,
            "has_api_key": settings.llm.has_credentials,
            "index_count": 0,
        }
        try:
            payload["index_count"] = get_pipeline().vector_store.count()
        except Exception as exc:
            payload["index_error"] = str(exc)
        return payload

    @app.post("/api/ask")
    def ask(request: AskRequest):
        try:
            return get_pipeline().ask(request.question, top_k=request.top_k).to_dict()
        except RAGError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ingest")
    def ingest(request: IngestRequest):
        try:
            source = Path(request.source_dir) if request.source_dir else None
            return get_pipeline().ingest(source_dir=source, reset=request.reset).to_dict()
        except RAGError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


@lru_cache(maxsize=1)
def _cached_pipeline() -> RAGPipeline:
    return build_pipeline()


app = create_app()


def _template_response(templates: Jinja2Templates, request: Request, name: str):
    first_param = next(iter(inspect.signature(templates.TemplateResponse).parameters))
    if first_param == "request":
        return templates.TemplateResponse(request, name, {})
    return templates.TemplateResponse(name, {"request": request})
