"""Tests for data preprocessing, PII anonymization, chunking, and ingestion."""

from __future__ import annotations

from pathlib import Path

from support_rag.config import get_settings
from support_rag.ingestion import (
    anonymize_text,
    chunk_text,
    detect_language,
    parse_chat_transcript,
    records_to_chunks,
    run_ingestion,
)
from support_rag.retrieval import HybridRetriever


def test_anonymize_text_redacts_pii() -> None:
    raw = "ایمیل من user@example.com و آی پی 192.168.1.10 و شماره 09123456789 و کد ملی 1234567890 است."
    cleaned = anonymize_text(raw)
    assert "[EMAIL]" in cleaned
    assert "[IP]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[NATIONAL_ID]" in cleaned
    assert "user@example.com" not in cleaned
    assert "192.168.1.10" not in cleaned
    assert "09123456789" not in cleaned
    assert "1234567890" not in cleaned


def test_detect_language() -> None:
    assert detect_language("سلام سرور روشن نمیشه") == "fa"
    assert detect_language("How do I rent an RTX 3080?") == "en"


def test_chunk_text_respects_bounds() -> None:
    text = " ".join(["word"] * 200)
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_parse_chat_transcript_and_ingest(tmp_path: Path) -> None:
    chat_file = tmp_path / "sample_chat.txt"
    chat_file.write_text(
        "chatId: 42\n"
        "کاربر (10:00): سلام، ایمیل من test@mail.com است. GPU 3080 ساعتی است؟\n"
        "اپراتور (10:01): خیر، حداقل اجاره 3 روز است.\n",
        encoding="utf-8",
    )
    pairs = parse_chat_transcript(chat_file)
    assert len(pairs) == 1
    assert "[EMAIL]" in pairs[0][0]
    assert "3 روز" in pairs[0][1]

    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma",
        collection_name="test_ingest",
    )
    retriever = HybridRetriever(settings)
    stats = run_ingestion(settings=settings, data_path=chat_file, retriever=retriever, reset=True)
    assert stats.documents_loaded == 1
    assert stats.chunks_indexed == 1


def test_records_to_chunks_splits_long_records() -> None:
    long_answer = " ".join(["پاسخ"] * 300)
    chunks = records_to_chunks(
        [{"id": "long1", "question": "سوال طولانی", "answer": long_answer}],
        chunk_size=200,
        overlap=40,
    )
    assert len(chunks) >= 2
    assert chunks[0].doc_id.startswith("long1_p")
