"""Tests for bilingual normalization, BM25, and HybridRetriever RRF."""

from __future__ import annotations

from pathlib import Path

from support_rag.config import get_settings
from support_rag.ingestion import run_ingestion
from support_rag.models import DocumentChunk
from support_rag.retrieval import BM25Index, HybridRetriever, normalize_bilingual


def test_normalize_bilingual_unifies_arabic_chars_and_digits() -> None:
    raw = "كارت گرافيك ۳۰۸۰"
    norm = normalize_bilingual(raw)
    assert norm == "کارت گرافیک 3080"


def test_bm25_ranks_matching_document_first() -> None:
    idx = BM25Index()
    idx.add_documents(
        [
            ("d1", "RTX 3080 minimum rental is 3 days on Ubuntu"),
            ("d2", "Shecan DNS fixes Google Drive download speed"),
        ]
    )
    hits = idx.search("RTX 3080 rental", top_k=2)
    assert hits
    assert hits[0][0] == "d1"


def test_hybrid_retriever_rrf_bilingual(tmp_path: Path) -> None:
    settings = get_settings(
        provider="mock",
        chroma_path=tmp_path / "chroma",
        collection_name="test_hybrid",
    )
    retriever = HybridRetriever(settings)
    retriever.index_chunks(
        [
            DocumentChunk(
                doc_id="gpu_3080",
                content="گرافیک RTX 3080 حداقل 3 روز اجاره دارد و ساعتی نیست.",
                category="gpu",
                language="fa",
            ),
            DocumentChunk(
                doc_id="dns_shecan",
                content="برای دانلود از گوگل درایو از DNS شکن استفاده کنید.",
                category="network",
                language="fa",
            ),
        ],
        reset=True,
    )
    results = retriever.retrieve("اجاره کارت گرافیک 3080 چند روز است؟", top_k=2)
    assert len(results) == 2
    assert results[0].doc_id == "gpu_3080"
    assert results[0].rrf_score > 0.0


def test_hybrid_retriever_hydrates_bm25_from_persisted_chroma(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_persist"
    settings = get_settings(
        provider="mock",
        chroma_path=chroma_dir,
        collection_name="persist_col",
        data_path=Path("data/sample_support_kb.jsonl"),
    )
    r1 = HybridRetriever(settings)
    stats = run_ingestion(settings=settings, retriever=r1, reset=True)
    assert stats.chunks_indexed > 0

    # New instance pointing to same persisted ChromaDB should auto-hydrate BM25
    r2 = HybridRetriever(settings)
    assert r2.collection_count == stats.chunks_indexed
    assert r2.bm25_count == stats.chunks_indexed
