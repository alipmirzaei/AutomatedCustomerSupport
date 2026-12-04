"""Unified SupportService facade used by CLI, FastAPI, Telegram bot, and Evals."""

from __future__ import annotations

import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from support_rag.config import Settings, get_settings
from support_rag.graph import build_corrective_rag_graph
from support_rag.ingestion import run_ingestion
from support_rag.llm import LLMClient, build_llm_client
from support_rag.models import ChatResponse, IngestStats, SystemStats
from support_rag.retrieval import HybridRetriever


class SupportService:
    """High-level facade encapsulating ingestion, retrieval, and LangGraph Corrective RAG."""

    def __init__(
        self,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        llm: LLMClient | None = None,
    ) -> None:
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

    def ingest(self, data_path: Path | None = None, reset: bool = False) -> IngestStats:
        """Ingest documents from JSONL/JSON/TXT into ChromaDB and BM25."""
        return run_ingestion(
            settings=self.settings,
            data_path=data_path,
            retriever=self.retriever,
            reset=reset,
        )

    def ask(self, query: str, thread_id: str = "default") -> ChatResponse:
        """Execute a single conversational turn through the Corrective RAG graph."""
        start = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "user_query": query,
        }
        final_state = self.graph.invoke(initial_state, config=config)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return ChatResponse(
            answer=str(final_state.get("answer", "")),
            intent=final_state.get("intent", "support_rag"),
            escalated=bool(final_state.get("escalated", False)),
            retry_count=int(final_state.get("retry_count", 0)),
            rewritten_query=str(final_state.get("rewritten_query", query)),
            citations=list(final_state.get("citations", [])),
            retrieved_docs=list(
                final_state.get("relevant_docs") or final_state.get("retrieved_docs") or []
            ),
            latency_ms=round(elapsed_ms, 2),
            thread_id=thread_id,
        )

    def stats(self) -> SystemStats:
        """Return current knowledge base and runtime configuration statistics."""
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
