"""Unified SupportService facade used by CLI, FastAPI, Telegram bot, and Evals."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from support_rag.config import ProviderType, Settings, get_settings
from support_rag.graph import build_corrective_rag_graph
from support_rag.ingestion import anonymize_text, chunk_text, run_ingestion
from support_rag.llm import LLMClient, build_llm_client
from support_rag.models import ChatResponse, IngestStats, RetrievedDoc, SystemStats
from support_rag.retrieval import HybridRetriever


class SupportService:
    """High-level facade encapsulating ingestion, retrieval, and LangGraph Corrective RAG."""

    def __init__(
        self,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.llm = llm or build_llm_client(self.settings)
        self.checkpointer = MemorySaver()
        self.graph = build_corrective_rag_graph(
            settings=self.settings,
            retriever=self.retriever,
            llm=self.llm,
            checkpointer=self.checkpointer,
        )

    def _resolve_graph(
        self,
        provider: ProviderType | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> tuple[Any, LLMClient]:
        if provider is None and model is None and api_key is None:
            return self.graph, self.llm

        updates: dict[str, Any] = {}
        if provider is not None:
            updates["provider"] = provider
        if model is not None:
            updates["model"] = model
        if api_key is not None:
            eff_provider = provider or self.settings.provider
            if eff_provider == "gemini":
                updates["gemini_api_key"] = api_key
            elif eff_provider == "openai_compatible":
                updates["openai_api_key"] = api_key

        override_settings = self.settings.model_copy(update=updates)
        override_llm = build_llm_client(override_settings)
        override_graph = build_corrective_rag_graph(
            settings=override_settings,
            retriever=self.retriever,
            llm=override_llm,
            checkpointer=self.checkpointer,
        )
        return override_graph, override_llm

    def ingest(self, data_path: Path | None = None, reset: bool = False) -> IngestStats:
        """Ingest documents from JSONL/JSON/TXT into ChromaDB and BM25."""
        with self._lock:
            return run_ingestion(
                settings=self.settings,
                data_path=data_path,
                retriever=self.retriever,
                reset=reset,
            )

    def ask(
        self,
        query: str,
        thread_id: str = "default",
        provider: ProviderType | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> ChatResponse:
        """Execute a single conversational turn through the Corrective RAG graph."""
        with self._lock:
            start = time.perf_counter()
            active_graph, active_llm = self._resolve_graph(
                provider=provider, model=model, api_key=api_key
            )
            ensure_fn = getattr(active_llm, "ensure_configured", None)
            if callable(ensure_fn):
                ensure_fn()
            config = {"configurable": {"thread_id": thread_id}}
            initial_state = {
                "messages": [HumanMessage(content=query)],
                "user_query": query,
            }
            final_state = active_graph.invoke(initial_state, config=config)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            return ChatResponse(
                answer=str(final_state.get("answer", "")),
                intent=final_state.get("intent", "support_rag"),
                escalated=bool(final_state.get("escalated", False)),
                abstained=bool(final_state.get("abstained", False)),
                retry_count=int(final_state.get("retry_count", 0)),
                rewritten_query=str(final_state.get("rewritten_query", query)),
                graph_path=list(final_state.get("graph_path", [])),
                citations=list(final_state.get("citations", [])),
                retrieved_docs=list(
                    final_state.get("relevant_docs") or final_state.get("retrieved_docs") or []
                ),
                latency_ms=round(elapsed_ms, 2),
                thread_id=thread_id,
            )

    def list_chunks(self, limit: int = 100, offset: int = 0) -> list[RetrievedDoc]:
        """Browse indexed knowledge base chunks."""
        with self._lock:
            return self.retriever.list_chunks(limit=limit, offset=offset)

    def search_chunks(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """Run HybridRetriever search without invoking an LLM."""
        with self._lock:
            return self.retriever.retrieve(query=query, top_k=top_k)

    def preview_ingest(self, text: str) -> dict[str, Any]:
        """Preview PII anonymization and chunking without mutating the index."""
        redacted = anonymize_text(text)
        chunks = chunk_text(
            redacted,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        return {
            "original_length": len(text),
            "redacted_text": redacted,
            "redacted_count": sum(
                redacted.count(tag) for tag in ("[EMAIL]", "[IP]", "[PHONE]", "[NATIONAL_ID]")
            ),
            "chunks": chunks,
        }

    def stats(self) -> SystemStats:
        """Return current knowledge base and runtime configuration statistics."""
        with self._lock:
            return SystemStats(
                provider=self.settings.provider,
                model=self.settings.model,
                embedding_backend=self.settings.embedding_backend,
                collection_name=self.settings.collection_name,
                chroma_path=str(self.settings.chroma_path),
                indexed_chunks=self.retriever.collection_count,
                bm25_docs=self.retriever.bm25_count,
                top_k=self.settings.top_k,
                max_retries=self.settings.max_retries,
            )
