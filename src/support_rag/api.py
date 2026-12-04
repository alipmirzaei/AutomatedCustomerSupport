"""FastAPI HTTP interface and Web Showcase Panel server for Support RAG."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from support_rag.config import ProviderType
from support_rag.models import ChatResponse, IngestStats, RetrievedDoc, SystemStats
from support_rag.service import SupportService

WEB_DIR = Path(__file__).resolve().parent / "web"
EVAL_BENCHMARK_PATH = Path("evals/benchmark.jsonl")
EVAL_LATEST_PATH = Path("evals/results/latest.json")


class ChatRequest(BaseModel):
    """Request payload for `/chat`."""

    query: str = Field(..., min_length=1, description="User question or message.")
    thread_id: str = Field(default="api-default", description="Conversation thread ID.")
    provider: ProviderType | None = Field(
        default=None, description="Optional session LLM provider."
    )
    model: str | None = Field(default=None, description="Optional session model name.")
    api_key: str | None = Field(default=None, description="Optional session-only API key.")


class IngestRequest(BaseModel):
    """Request payload for `/ingest`."""

    data_path: str | None = Field(default=None, description="Optional path to JSONL/JSON/TXT data.")
    reset: bool = Field(
        default=False, description="Whether to reset the collection before ingesting."
    )


class IngestPreviewRequest(BaseModel):
    """Request payload for `/ingest/preview`."""

    text: str = Field(..., min_length=1, description="Raw support log or FAQ text to preview.")


class IngestPreviewResponse(BaseModel):
    """Response payload for `/ingest/preview`."""

    original_length: int
    redacted_text: str
    redacted_count: int
    chunks: list[str]


class ChunksResponse(BaseModel):
    """Response payload for `/chunks`."""

    mode: str
    total: int
    items: list[RetrievedDoc]


def _ensure_seeded(svc: SupportService) -> None:
    """Auto-ingest sample KB on startup if collection is empty."""
    if svc.retriever.collection_count == 0 and svc.settings.data_path.exists():
        svc.ingest(data_path=svc.settings.data_path, reset=False)


def create_app(service: SupportService | None = None) -> FastAPI:
    """Create a FastAPI application wired to a SupportService instance."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if app_instance.state.service is None:
            app_instance.state.service = SupportService()
        _ensure_seeded(app_instance.state.service)
        yield

    app = FastAPI(
        title="Automated Customer Support — Corrective RAG API",
        version="0.2.0",
        description="LangGraph Corrective RAG API with Hybrid BM25 + ChromaDB retrieval.",
        lifespan=lifespan,
    )
    app.state.service = service

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _get_service() -> SupportService:
        if app.state.service is None:
            app.state.service = SupportService()
        svc: SupportService = app.state.service
        _ensure_seeded(svc)
        return svc

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health(svc: SupportService = Depends(_get_service)) -> dict[str, Any]:  # noqa: B008
        cfg = svc.settings
        if cfg.provider == "gemini":
            key_ok = bool(cfg.gemini_api_key)
        elif cfg.provider == "openai_compatible":
            key_ok = bool(cfg.openai_api_key)
        else:
            key_ok = True
        return {
            "status": "ok",
            "service": "support-rag",
            "version": "0.2.0",
            "provider": cfg.provider,
            "api_key_configured": key_ok,
        }

    @app.get("/stats", response_model=SystemStats)
    def stats(svc: SupportService = Depends(_get_service)) -> SystemStats:  # noqa: B008
        return svc.stats()

    @app.get("/chunks", response_model=ChunksResponse)
    def chunks(
        q: str | None = Query(default=None, description="Optional hybrid search query."),
        top_k: int = Query(default=5, ge=1, le=20),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        svc: SupportService = Depends(_get_service),  # noqa: B008
    ) -> ChunksResponse:
        if q and q.strip():
            items = svc.search_chunks(query=q.strip(), top_k=top_k)
            return ChunksResponse(mode="search", total=len(items), items=items)
        items = svc.list_chunks(limit=limit, offset=offset)
        return ChunksResponse(mode="browse", total=svc.retriever.collection_count, items=items)

    @app.post("/ingest/preview", response_model=IngestPreviewResponse)
    def ingest_preview(
        payload: IngestPreviewRequest,
        svc: SupportService = Depends(_get_service),  # noqa: B008
    ) -> IngestPreviewResponse:
        result = svc.preview_ingest(payload.text)
        return IngestPreviewResponse(**result)

    @app.get("/evals")
    def evals() -> dict[str, Any]:
        cases: list[dict[str, Any]] = []
        if EVAL_BENCHMARK_PATH.exists():
            for line in EVAL_BENCHMARK_PATH.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    cases.append(json.loads(stripped))

        categories = dict(Counter(str(c.get("case_type", "unknown")) for c in cases))
        languages = dict(Counter(str(c.get("language", "unknown")) for c in cases))
        latest: dict[str, Any] | None = None
        if EVAL_LATEST_PATH.exists():
            latest = json.loads(EVAL_LATEST_PATH.read_text(encoding="utf-8"))

        return {
            "total_cases": len(cases),
            "categories": categories,
            "languages": languages,
            "cases": cases,
            "latest_results": latest,
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(
        payload: ChatRequest,
        svc: SupportService = Depends(_get_service),  # noqa: B008
    ) -> ChatResponse:
        try:
            return svc.ask(
                query=payload.query,
                thread_id=payload.thread_id,
                provider=payload.provider,
                model=payload.model,
                api_key=payload.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest", response_model=IngestStats)
    def ingest(
        payload: IngestRequest,
        svc: SupportService = Depends(_get_service),  # noqa: B008
    ) -> IngestStats:
        target = Path(payload.data_path) if payload.data_path else None
        try:
            return svc.ingest(data_path=target, reset=payload.reset)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
