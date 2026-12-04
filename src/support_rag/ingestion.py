"""Data preprocessing, PII anonymization, chunking, and ingestion pipeline."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from support_rag.config import Settings
from support_rag.models import DocumentChunk, IngestStats
from support_rag.retrieval import HybridRetriever

# PII anonymization patterns preserved & modernized from legacy preprocessingdb.py
_ANON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
    (re.compile(r"(?:\b09|\+989)\d{9}\b|\b0\d{10}\b"), "[PHONE]"),
    (re.compile(r"(کد ملی\s*[:\s]*)\d{10}\b"), r"\1[NATIONAL_ID]"),
]

_SKIP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^(?:chatId|آدرس گفتگو|نام|ip|ایمیل|سیستم عامل|مرورگر|کشور|توضیحات|اولین بازدید|آخرین بازدید|تعداد بازدید|اپراتور پاسخگو)\s*:",
        re.IGNORECASE,
    ),
    re.compile(r"^-+\s+.*?\s+\d+\s+.*? \d{4}\s+-+$"),
    re.compile(r"^\S+\.(?:png|jpe?g|gif|pdf|zip)\s*\|"),
    re.compile(r"^\[.*\(\d{2}:\d{2}\)\s*\]$"),
]
_TURN_PATTERN = re.compile(r"^(.*?)\s*\((\d{2}:\d{2})\):\s*(.*)")


def anonymize_text(text: str) -> str:
    """Redact emails, IPv4 addresses, Iranian phone numbers, and national IDs."""
    if not text:
        return ""
    cleaned = text.replace("\u0000", "")
    for pattern, repl in _ANON_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_language(text: str) -> str:
    """Detect primary script ('fa' if Persian/Arabic chars present, else 'en')."""
    if re.search(r"[\u0600-\u06FF]", text):
        return "fa"
    return "en"


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    """Split long text into overlapping character-bounded chunks on word boundaries."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + chunk_size // 2:
                end = split_at
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def parse_chat_transcript(path: Path) -> list[tuple[str, str]]:
    """Parse a raw `.txt` customer support chat log into `(user_msg, support_msg)` pairs."""
    turns: list[tuple[str, str]] = []
    current_speaker: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        if current_speaker and current_lines:
            turns.append((current_speaker, "\n".join(current_lines).strip()))

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or any(p.match(line) for p in _SKIP_PATTERNS):
            _flush()
            current_speaker = None
            current_lines = []
            continue

        match = _TURN_PATTERN.match(line)
        if match:
            _flush()
            speaker, _time, msg = match.groups()
            current_speaker = "user" if speaker.lower().startswith("کاربر") else "support"
            anon = anonymize_text(msg)
            current_lines = [anon] if anon else []
        elif current_speaker:
            anon = anonymize_text(line)
            if anon:
                current_lines.append(anon)

    _flush()

    pairs: list[tuple[str, str]] = []
    pending_user: list[str] = []
    pending_support: list[str] = []
    for speaker, text in turns:
        if speaker == "user":
            if pending_user and pending_support:
                pairs.append(("\n".join(pending_user), "\n".join(pending_support)))
                pending_user, pending_support = [], []
            pending_user.append(text)
        else:
            if pending_user:
                pending_support.append(text)
    if pending_user and pending_support:
        pairs.append(("\n".join(pending_user), "\n".join(pending_support)))
    return pairs


def load_records(data_path: Path) -> list[dict[str, Any]]:
    """Load KB records from `.jsonl`, `.json`, or a directory of `.txt` chat transcripts."""
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    if data_path.is_dir():
        records: list[dict[str, Any]] = []
        for txt_file in sorted(data_path.glob("*.txt")):
            for idx, (user_q, support_a) in enumerate(parse_chat_transcript(txt_file)):
                records.append(
                    {
                        "id": f"{txt_file.stem}_{idx}",
                        "question": user_q,
                        "answer": support_a,
                        "category": "chat_log",
                        "source": txt_file.name,
                    }
                )
        return records

    suffix = data_path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        for line in data_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records

    if suffix == ".json":
        raw = json.loads(data_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw
        raise ValueError(f"Expected JSON array in {data_path}")

    if suffix == ".txt":
        return [
            {
                "id": f"{data_path.stem}_{idx}",
                "question": q,
                "answer": a,
                "category": "chat_log",
                "source": data_path.name,
            }
            for idx, (q, a) in enumerate(parse_chat_transcript(data_path))
        ]

    raise ValueError(f"Unsupported data format: {data_path}")


def records_to_chunks(
    records: list[dict[str, Any]],
    chunk_size: int = 600,
    overlap: int = 80,
) -> list[DocumentChunk]:
    """Convert raw KB records into anonymized, chunked DocumentChunk objects."""
    chunks: list[DocumentChunk] = []
    for idx, rec in enumerate(records):
        question = anonymize_text(str(rec.get("question", rec.get("User Query", ""))).strip())
        answer = anonymize_text(
            str(rec.get("answer", rec.get("ground_truth", rec.get("Support Response", "")))).strip()
        )
        content_raw = str(rec.get("content", "")).strip()

        if content_raw:
            full_text = anonymize_text(content_raw)
        elif question and answer:
            full_text = f"User Query:\n{question}\n\nSupport Response:\n{answer}"
        else:
            continue

        base_id = str(rec.get("id") or hashlib.sha1(full_text.encode("utf-8")).hexdigest()[:12])
        category = str(rec.get("category", "general"))
        source = str(rec.get("source", "kb"))
        lang = str(rec.get("language") or detect_language(full_text))

        parts = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap)
        for part_idx, part in enumerate(parts):
            doc_id = base_id if len(parts) == 1 else f"{base_id}_p{part_idx}"
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    content=part,
                    question=question,
                    answer=answer,
                    category=category,
                    language=lang,
                    source=source,
                    metadata={"record_index": idx, "chunk_index": part_idx},
                )
            )
    return chunks


def run_ingestion(
    settings: Settings,
    data_path: Path | None = None,
    retriever: HybridRetriever | None = None,
    reset: bool = False,
) -> IngestStats:
    """Execute the full ingestion pipeline: load -> anonymize -> chunk -> index."""
    target = data_path or settings.data_path
    records = load_records(target)
    chunks = records_to_chunks(
        records,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    active_retriever = retriever or HybridRetriever(settings)
    indexed = active_retriever.index_chunks(chunks, reset=reset)
    return IngestStats(
        documents_loaded=len(records),
        chunks_indexed=indexed,
        collection_name=settings.collection_name,
        chroma_path=str(settings.chroma_path),
        embedding_backend=settings.embedding_backend,
    )
