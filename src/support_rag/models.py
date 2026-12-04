"""Shared Pydantic domain models for Support RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IntentType = Literal["greeting", "support_rag", "escalate"]


class DocumentChunk(BaseModel):
    """A single preprocessed knowledge-base chunk ready for indexing."""

    doc_id: str
    content: str
    question: str = ""
    answer: str = ""
    category: str = "general"
    language: str = "fa"
    source: str = "kb"
    metadata: dict[str, str | int | float] = Field(default_factory=dict)


class RetrievedDoc(BaseModel):
    """A retrieved document with fusion and grading metadata."""

    doc_id: str
    content: str
    category: str = "general"
    source: str = "kb"
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    relevant: bool = False
    grade_reason: str = ""


class ChatResponse(BaseModel):
    """Structured response returned by SupportService across CLI, API, and Telegram."""

    answer: str
    intent: IntentType
    escalated: bool = False
    abstained: bool = False
    retry_count: int = 0
    rewritten_query: str = ""
    graph_path: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = Field(default_factory=list)
    latency_ms: float = 0.0
    thread_id: str = "default"


class IngestStats(BaseModel):
    """Summary statistics from an ingestion run."""

    documents_loaded: int
    chunks_indexed: int
    collection_name: str
    chroma_path: str
    embedding_backend: str


class SystemStats(BaseModel):
    """Runtime statistics for the knowledge base and configuration."""

    provider: str
    model: str
    embedding_backend: str
    collection_name: str
    chroma_path: str
    indexed_chunks: int
    bm25_docs: int
    top_k: int
    max_retries: int
