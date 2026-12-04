"""Tests for LangGraph Corrective RAG conditional routing, retry loop, and memory."""

from __future__ import annotations

import json
from pathlib import Path

from support_rag.config import get_settings
from support_rag.ingestion import run_ingestion
from support_rag.retrieval import HybridRetriever
from support_rag.service import SupportService


class RetryThenRecoverLLM:
    """Mock LLM that rejects docs on first grade pass, rewrites, then accepts on retry."""

    def __init__(self) -> None:
        self.grade_calls = 0
        self.rewrite_calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        sys_lower = system_prompt.lower()
        if "triage" in sys_lower:
            return json.dumps({"intent": "support_rag", "rewritten_query": "unmatched xyzzy"})
        if "grade" in sys_lower:
            self.grade_calls += 1
            # Reject all docs until a retry rewrite has happened
            relevant = self.rewrite_calls >= 1
            return json.dumps({"relevant": relevant, "reason": "staged test"})
        if "rewrite" in sys_lower:
            self.rewrite_calls += 1
            return "RTX 3080 rental 3 days"
        return "RTX 3080 has a 3-day minimum rental [kb_en_rtx3080]."


class AlwaysIrrelevantLLM:
    """Mock LLM that always grades retrieved docs as irrelevant to trigger escalation."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        sys_lower = system_prompt.lower()
        if "triage" in sys_lower:
            return json.dumps({"intent": "support_rag", "rewritten_query": "quantum flux"})
        if "grade" in sys_lower:
            return json.dumps({"relevant": False, "reason": "off-topic"})
        if "rewrite" in sys_lower:
            return "quantum flux capacitor"
        return "Should not be called"


def _make_service(
    tmp_path: Path, llm: object | None = None, max_retries: int = 2
) -> SupportService:
    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma",
        collection_name="test_graph",
        data_path=Path("data/sample_support_kb.jsonl"),
        max_retries=max_retries,
    )
    retriever = HybridRetriever(settings)
    run_ingestion(settings=settings, retriever=retriever, reset=True)
    return SupportService(settings=settings, retriever=retriever, llm=llm)  # type: ignore[arg-type]


def test_greeting_bypasses_retrieval(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    res = svc.ask("سلام", thread_id="t-greet")
    assert res.intent == "greeting"
    assert res.escalated is False
    assert res.retrieved_docs == []
    assert res.retry_count == 0


def test_explicit_escalation_path(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    res = svc.ask(
        "I want to speak to a human manager about a legal refund dispute", thread_id="t-esc"
    )
    assert res.intent == "escalate"
    assert res.escalated is True
    assert res.citations == []


def test_corrective_rag_happy_path_with_citations(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    res = svc.ask("شرایط اجاره GPU 3080 چیست؟", thread_id="t-rag")
    assert res.intent == "support_rag"
    assert res.escalated is False
    assert "kb_gpu_3080" in res.citations
    assert "[kb_gpu_3080]" in res.answer


def test_corrective_rag_retry_loop_recovers(tmp_path: Path) -> None:
    llm = RetryThenRecoverLLM()
    svc = _make_service(tmp_path, llm=llm, max_retries=2)
    res = svc.ask("Can I rent 3080?", thread_id="t-retry")
    assert llm.rewrite_calls == 1
    assert res.retry_count == 1
    assert res.escalated is False
    assert "kb_en_rtx3080" in res.citations


def test_corrective_rag_exhausts_retries_and_escalates(tmp_path: Path) -> None:
    llm = AlwaysIrrelevantLLM()
    svc = _make_service(tmp_path, llm=llm, max_retries=2)
    res = svc.ask("What is the weather on Mars?", thread_id="t-exhaust")
    assert res.retry_count == 2
    assert res.escalated is True
    assert res.citations == []


def test_multiturn_memory_saver_persists_thread_history(tmp_path: Path) -> None:
    svc = _make_service(tmp_path)
    svc.ask("سلام", thread_id="thread-42")
    svc.ask("بسته های ساعتی GPU چگونه محاسبه می شوند؟", thread_id="thread-42")

    state = svc.graph.get_state({"configurable": {"thread_id": "thread-42"}})
    messages = state.values.get("messages", [])
    # 2 user turns + 2 assistant turns = 4 messages persisted in checkpointer
    assert len(messages) == 4
