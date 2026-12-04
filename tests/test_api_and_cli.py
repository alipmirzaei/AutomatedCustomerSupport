"""Tests for FastAPI endpoints and Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from support_rag.api import create_app
from support_rag.cli import app as cli_app
from support_rag.config import get_settings
from support_rag.retrieval import HybridRetriever
from support_rag.service import SupportService


def test_fastapi_endpoints(tmp_path: Path) -> None:
    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma_api",
        collection_name="api_col",
        data_path=Path("data/sample_support_kb.jsonl"),
    )
    service = SupportService(settings=settings, retriever=HybridRetriever(settings))
    client = TestClient(create_app(service=service))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ingest = client.post("/ingest", json={"reset": True})
    assert ingest.status_code == 200
    assert ingest.json()["chunks_indexed"] >= 10

    stats = client.get("/stats")
    assert stats.status_code == 200
    assert stats.json()["indexed_chunks"] >= 10

    chat = client.post(
        "/chat",
        json={"query": "How does hourly GPU billing work?", "thread_id": "api-t1"},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["intent"] == "support_rag"
    assert body["escalated"] is False
    assert body["citations"]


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
