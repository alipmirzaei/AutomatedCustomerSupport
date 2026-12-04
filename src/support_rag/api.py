"""FastAPI HTTP interface for Automated Customer Support Corrective RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from support_rag.models import ChatResponse, IngestStats, SystemStats
from support_rag.service import SupportService


class ChatRequest(BaseModel):
    """Request payload for `/chat`."""

    query: str = Field(..., min_length=1, description="User question or message.")
    thread_id: str = Field(default="api-default", description="Conversation thread ID.")


class IngestRequest(BaseModel):
    """Request payload for `/ingest`."""

    data_path: str | None = Field(default=None, description="Optional path to JSONL/JSON/TXT data.")
    reset: bool = Field(
        default=False, description="Whether to reset the collection before ingesting."
    )


def create_app(service: SupportService | None = None) -> FastAPI:
    """Create a FastAPI application wired to a SupportService instance."""
    app = FastAPI(
        title="Automated Customer Support — Corrective RAG API",
        version="0.2.0",
        description="LangGraph Corrective RAG API with Hybrid BM25 + ChromaDB retrieval.",
    )
    app.state.service = service

    def _get_service() -> SupportService:
        if app.state.service is None:
            app.state.service = SupportService()
        svc: SupportService = app.state.service
        return svc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "support-rag", "version": "0.2.0"}

    @app.get("/stats", response_model=SystemStats)
    def stats(svc: SupportService = Depends(_get_service)) -> SystemStats:  # noqa: B008
        return svc.stats()

    @app.post("/chat", response_model=ChatResponse)
    def chat(
        payload: ChatRequest,
        svc: SupportService = Depends(_get_service),  # noqa: B008
    ) -> ChatResponse:
        return svc.ask(query=payload.query, thread_id=payload.thread_id)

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
