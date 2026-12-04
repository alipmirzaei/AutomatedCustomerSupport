"""Tests for FastAPI endpoints, Web Showcase Panel, concurrency, and Typer CLI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from support_rag.api import create_app
from support_rag.cli import app as cli_app
from support_rag.config import get_settings
from support_rag.retrieval import HybridRetriever
from support_rag.service import SupportService


def test_fastapi_endpoints_and_web_panel(tmp_path: Path) -> None:
    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma_api",
        collection_name="api_col",
        data_path=Path("data/sample_support_kb.jsonl"),
    )
    service = SupportService(settings=settings, retriever=HybridRetriever(settings))
    client = TestClient(create_app(service=service))

    # Auto-seeded on first request
    stats = client.get("/stats")
    assert stats.status_code == 200
    assert stats.json()["indexed_chunks"] >= 10

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Web Showcase Panel & static assets
    root = client.get("/")
    assert root.status_code == 200
    assert "LangGraph Execution Inspector" in root.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "light-dark(" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "innerHTML" not in js.text

    # Browse and search /chunks
    browse = client.get("/chunks")
    assert browse.status_code == 200
    assert browse.json()["mode"] == "browse"
    assert browse.json()["total"] >= 10

    search = client.get("/chunks", params={"q": "GPU 3080", "top_k": 3})
    assert search.status_code == 200
    assert search.json()["mode"] == "search"
    assert len(search.json()["items"]) >= 1

    # PII redaction preview does not mutate index
    before_count = client.get("/stats").json()["indexed_chunks"]
    preview = client.post(
        "/ingest/preview",
        json={"text": "ایمیل ali@example.com و موبایل 09123456789 و آی پی 10.0.0.1"},
    )
    assert preview.status_code == 200
    p_body = preview.json()
    assert "[EMAIL]" in p_body["redacted_text"]
    assert "[PHONE]" in p_body["redacted_text"]
    assert "[IP]" in p_body["redacted_text"]
    assert p_body["redacted_count"] == 3
    assert client.get("/stats").json()["indexed_chunks"] == before_count

    # Evals endpoint
    evals = client.get("/evals")
    assert evals.status_code == 200
    assert evals.json()["total_cases"] >= 10

    # Chat observability fields
    chat = client.post(
        "/chat",
        json={"query": "How does hourly GPU billing work?", "thread_id": "api-t1"},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["intent"] == "support_rag"
    assert body["escalated"] is False
    assert body["abstained"] is False
    assert body["graph_path"] == [
        "triage_and_rewrite",
        "hybrid_retrieve",
        "grade_documents",
        "generate_answer",
    ]
    assert body["citations"]


def test_fastapi_concurrent_requests(tmp_path: Path) -> None:
    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma_concurrent",
        collection_name="concurrent_col",
        data_path=Path("data/sample_support_kb.jsonl"),
    )
    service = SupportService(settings=settings, retriever=HybridRetriever(settings))
    client = TestClient(create_app(service=service))

    queries = [
        "شرایط اجاره GPU 3080 چیست؟",
        "How does hourly GPU billing work?",
        "سلام",
        "What is the price of Bitcoin?",
        "تفاوت کارت گرافیک RTX و Tesla چیست؟",
        "How do I download a folder from Ubuntu?",
    ]

    def _call(idx: int) -> int:
        q = queries[idx % len(queries)]
        res = client.post("/chat", json={"query": q, "thread_id": f"conc-{idx}"})
        return res.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_call, range(12)))

    assert all(code == 200 for code in statuses)


def test_fastapi_starts_without_gemini_api_key(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("SUPPORT_RAG_GEMINI_API_KEY", raising=False)  # type: ignore[attr-defined]

    settings = get_settings(
        provider="gemini",
        gemini_api_key=None,
        chroma_path=tmp_path / "chroma_nokey",
        collection_name="nokey_col",
        data_path=Path("data/sample_support_kb.jsonl"),
    )
    service = SupportService(settings=settings, retriever=HybridRetriever(settings))
    client = TestClient(create_app(service=service))

    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["api_key_configured"] is False
    assert client.get("/chunks").status_code == 200
    assert client.post("/ingest/preview", json={"text": "test@example.com"}).status_code == 200
    assert client.get("/evals").status_code == 200

    chat_res = client.post("/chat", json={"query": "شرایط اجاره GPU 3080 چیست؟"})
    assert chat_res.status_code == 400
    assert "GEMINI_API_KEY" in chat_res.json()["detail"]


def test_cli_stats_and_ask_smoke(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setenv("SUPPORT_RAG_PROVIDER", "mock")  # type: ignore[attr-defined]
    monkeypatch.setenv("SUPPORT_RAG_CHROMA_PATH", str(tmp_path / "chroma_cli"))  # type: ignore[attr-defined]
    monkeypatch.setenv("SUPPORT_RAG_DATA_PATH", "data/sample_support_kb.jsonl")  # type: ignore[attr-defined]

    runner = CliRunner()
    res_ingest = runner.invoke(cli_app, ["ingest", "--reset"])
    assert res_ingest.exit_code == 0

    res_stats = runner.invoke(cli_app, ["stats"])
    assert res_stats.exit_code == 0
    assert "Support RAG System Stats" in res_stats.stdout

    res_ask = runner.invoke(cli_app, ["ask", "سلام", "--provider", "mock"])
    assert res_ask.exit_code == 0
